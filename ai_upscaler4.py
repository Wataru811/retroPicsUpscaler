import sys
import ssl
import torchvision.transforms.functional

# SSL証明書の検証を無効化（macOSでの証明書エラー回避）
ssl._create_default_https_context = ssl._create_unverified_context

# --- メンテナンス可能な実行時パッチ ---
try:
    import torchvision.transforms.functional_tensor
except ImportError:
    from types import ModuleType
    mock_module = ModuleType("torchvision.transforms.functional_tensor")
    mock_module.rgb_to_grayscale = torchvision.transforms.functional.rgb_to_grayscale
    sys.modules["torchvision.transforms.functional_tensor"] = mock_module
# ----------------------------------

import cv2
import os
import glob
import argparse
import tempfile
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from basicsr.archs.swinir_arch import SwinIR

class AIUpscaleEngine4:
    def __init__(self, device='mps', refine_method='swinir', refine_strength=0.5, edge_refine=True):
        """
        Args:
            device: 使用デバイス ('mps', 'cuda', 'cpu')
            refine_method: 精緻化手法 ('swinir', 'animesharp', 'none')
            refine_strength: 精緻化の強度 (0.0-1.0, 0.0=無効, 1.0=最大)
            edge_refine: OpenCVエッジ調整を有効にするか
        """
        self.device = self._get_device(device)
        self.refine_method = refine_method
        self.refine_strength = refine_strength
        self.edge_refine = edge_refine
        self.window_size = 8
        self.scale = 4
        
        # Real-ESRGAN初期化（ベース作成）
        print("[*] Initializing Real-ESRGAN (Anime 6B)...")
        self.realesrgan = self._init_realesrgan()
        print("[*] Real-ESRGAN loaded")
        
        # 精緻化モデル初期化
        if refine_method == 'swinir' and refine_strength > 0:
            print("[*] Initializing SwinIR model...")
            self.refine_model = self._init_swinir()
            print("[*] SwinIR model loaded")
        elif refine_method == 'animesharp' and refine_strength > 0:
            print("[*] Initializing 4x-AnimeSharp model...")
            self.refine_model = self._init_animesharp()
            print("[*] 4x-AnimeSharp model loaded")
        else:
            self.refine_model = None

    def _get_device(self, device_str):
        """デバイスを取得"""
        if device_str == 'mps':
            if torch.backends.mps.is_available():
                return torch.device('mps')
            else:
                print("[!] MPS not available, using CPU")
                return torch.device('cpu')
        elif device_str == 'cuda':
            if torch.cuda.is_available():
                return torch.device('cuda')
            else:
                print("[!] CUDA not available, using CPU")
                return torch.device('cpu')
        else:
            return torch.device('cpu')

    def _init_realesrgan(self):
        """Real-ESRGAN Anime 6B初期化（ベース作成）"""
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
        model_path = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth'
        
        return RealESRGANer(
            scale=4,
            model_path=model_path,
            model=model,
            tile=800,
            half=False,
            device=self.device
        )

    def _init_swinir(self):
        """SwinIRモデルの初期化（精緻化用）"""
        # Real-world SR Medium model（4倍アップスケール用）
        # 既に4倍されている画像に対しては、1/4に縮小してから処理し、元のサイズに戻す
        model = SwinIR(
            upscale=4,  # 4倍アップスケール用モデル
            in_chans=3,
            img_size=64,
            window_size=self.window_size,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler='nearest+conv',  # Real-world SR用
            resi_connection='1conv'
        )
        
        model_filename = '003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth'
        model_path = self._get_model_path(model_filename)
        
        # モデルをダウンロード（必要に応じて）
        if not os.path.exists(model_path):
            print(f"[*] Downloading SwinIR model...")
            model_urls = [
                'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth',
                'https://huggingface.co/spaces/akhaliq/SwinIR/resolve/main/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth'
            ]
            
            downloaded = False
            for model_url in model_urls:
                try:
                    from basicsr.utils.download_util import load_file_from_url
                    print(f"[*] Trying URL: {model_url}")
                    downloaded_path = load_file_from_url(
                        url=model_url,
                        model_dir=os.path.dirname(model_path),
                        progress=True,
                        file_name=os.path.basename(model_path)
                    )
                    if os.path.exists(downloaded_path):
                        model_path = downloaded_path
                        downloaded = True
                        break
                except Exception as e:
                    print(f"[!] Failed: {e}")
                    continue
            
            if not downloaded:
                raise RuntimeError(f"Failed to download SwinIR model. Please download manually.")
        
        # モデルの重みを読み込み
        print(f"[*] Loading SwinIR model weights from {model_path}...")
        pretrained_model = torch.load(model_path, map_location=self.device)
        
        if 'params_ema' in pretrained_model:
            model.load_state_dict(pretrained_model['params_ema'], strict=False)
        elif 'params' in pretrained_model:
            model.load_state_dict(pretrained_model['params'], strict=False)
        else:
            model.load_state_dict(pretrained_model, strict=False)
        
        model.eval()
        model = model.to(self.device)
        
        return model

    def _init_animesharp(self):
        """4x-AnimeSharpモデルの初期化"""
        raise NotImplementedError("4x-AnimeSharp is not yet implemented. Please use --refine-method swinir instead.")

    def _get_model_path(self, filename):
        """モデルファイルのパスを取得"""
        models_dir = os.path.join(os.path.dirname(__file__), 'models')
        os.makedirs(models_dir, exist_ok=True)
        return os.path.join(models_dir, filename)

    def _stage_1_realesrgan_base(self, img):
        """Stage 1: Real-ESRGAN Anime 6Bで4倍アップスケール（ベース作成）"""
        output, _ = self.realesrgan.enhance(img, outscale=4)
        return output

    def _stage_2_refine(self, img):
        """Stage 2: SwinIRまたは4x-AnimeSharpで精緻化"""
        if self.refine_model is None or self.refine_strength <= 0:
            return img
        
        if self.refine_method == 'swinir':
            return self._refine_with_swinir(img)
        elif self.refine_method == 'animesharp':
            return self._refine_with_animesharp(img)
        else:
            return img

    def _refine_with_swinir(self, img):
        """SwinIRで精緻化（軽量版：強度に応じてブレンド）
        
        既に4倍されている画像に対して、軽くSwinIRを適用して精緻化
        強度が低い場合は、元画像とのブレンドで品質劣化を防ぐ
        """
        if self.refine_strength <= 0:
            return img
        
        original_h, original_w = img.shape[:2]
        
        # 強度に応じて縮小率を調整（強度が低いほど縮小率を小さく）
        # refine_strength=1.0 → 1/4, refine_strength=0.5 → 1/2, refine_strength=0.25 → 3/4
        scale_factor = 1.0 / (1.0 + 3.0 * self.refine_strength)
        small_h = int(original_h * scale_factor)
        small_w = int(original_w * scale_factor)
        
        # 8の倍数に調整
        small_h = (small_h // 8) * 8
        small_w = (small_w // 8) * 8
        
        if small_h < 64 or small_w < 64:
            # 小さすぎる場合はスキップ
            print(f"  [Warning] Image too small for SwinIR refinement, skipping")
            return img
        
        img_small = cv2.resize(img, (small_w, small_h), interpolation=cv2.INTER_LANCZOS4)
        
        # 前処理
        img_rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(np.transpose(img_rgb, (2, 0, 1))).float()
        img_tensor = img_tensor.unsqueeze(0) / 255.0
        img_tensor = img_tensor.to(self.device)
        
        # ウィンドウサイズの倍数にパディング
        _, _, h, w = img_tensor.shape
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        img_tensor = F.pad(img_tensor, (0, mod_pad_w, 0, mod_pad_h), mode='reflect')
        
        # 推論（SwinIRで4倍アップスケール）
        with torch.no_grad():
            output_tensor = self.refine_model(img_tensor)
        
        # パディングを除去
        output_h = small_h * 4 - mod_pad_h * 4
        output_w = small_w * 4 - mod_pad_w * 4
        output_tensor = output_tensor[:, :, :output_h, :output_w]
        
        # 後処理
        output_np = output_tensor.squeeze(0).cpu().numpy()
        output_np = np.transpose(output_np, (1, 2, 0))
        output_np = np.clip(output_np * 255.0, 0, 255).astype(np.uint8)
        output_bgr = cv2.cvtColor(output_np, cv2.COLOR_RGB2BGR)
        
        # 元のサイズにリサイズ
        output_refined = cv2.resize(output_bgr, (original_w, original_h), interpolation=cv2.INTER_LANCZOS4)
        
        # 強度に応じて元画像とブレンド（品質劣化を防ぐ）
        if self.refine_strength < 1.0:
            output_final = cv2.addWeighted(img, 1.0 - self.refine_strength, output_refined, self.refine_strength, 0)
        else:
            output_final = output_refined
        
        return output_final

    def _refine_with_animesharp(self, img):
        """4x-AnimeSharpで精緻化"""
        raise NotImplementedError("4x-AnimeSharp is not yet implemented. Please use --refine-method swinir instead.")

    def _stage_3_edge_refinement(self, img):
        """Stage 3: OpenCVによるエッジ調整（軽量版）"""
        if not self.edge_refine:
            return img
        
        # 1. バイラテラルフィルタ（軽めの設定でAIの微細なノイズを平滑化）
        # パラメータを軽量化（d=5, sigmaColor=50, sigmaSpace=50）
        refined = cv2.bilateralFilter(img, d=5, sigmaColor=50, sigmaSpace=50)
        
        # 2. アンシャープマスキング（軽めの強調）
        # パラメータを軽量化（強度1.3, ブレンド-0.3）
        gaussian_3 = cv2.GaussianBlur(refined, (0, 0), 1.5)
        unsharp_image = cv2.addWeighted(refined, 1.3, gaussian_3, -0.3, 0)
        
        return unsharp_image

    def run_pipeline(self, input_path, output_path=None):
        """一連の処理を実行し保存する
        
        Args:
            input_path: 入力画像パス
            output_path: 出力画像パス（Noneの場合は保存しない）
        
        Returns:
            tuple: (success: bool, final_img: np.ndarray or None)
        """
        img = cv2.imread(input_path)
        if img is None:
            print(f"[!] Error: Could not read {input_path}")
            return False, None

        try:
            # Stage 1: Real-ESRGAN Anime 6Bでベース作成
            print("  [Stage 1] Real-ESRGAN (Anime 6B) upscaling...")
            img_s1 = self._stage_1_realesrgan_base(img)
            print(f"  [Stage 1] Complete: {img_s1.shape[1]}x{img_s1.shape[0]}")
            
            # Stage 2: SwinIRまたは4x-AnimeSharpで精緻化
            if self.refine_model is not None and self.refine_strength > 0:
                print(f"  [Stage 2] {self.refine_method.upper()} refinement (strength: {self.refine_strength})...")
                img_s2 = self._stage_2_refine(img_s1)
                print(f"  [Stage 2] Complete: {img_s2.shape[1]}x{img_s2.shape[0]}")
            else:
                print("  [Stage 2] Skipped (refinement disabled)")
                img_s2 = img_s1
            
            # Stage 3: OpenCVによるエッジ調整
            if self.edge_refine:
                print("  [Stage 3] OpenCV edge refinement...")
                final_img = self._stage_3_edge_refinement(img_s2)
                print(f"  [Stage 3] Complete: {final_img.shape[1]}x{final_img.shape[0]}")
            else:
                print("  [Stage 3] Skipped (edge refinement disabled)")
                final_img = img_s2
            
            if output_path:
                cv2.imwrite(output_path, final_img)
            return True, final_img
        except Exception as e:
            print(f"[!] Pipeline Error on {input_path}: {e}")
            import traceback
            traceback.print_exc()
            return False, None

def convert_to_jpg_if_needed(input_path):
    """png/webpをjpgに変換（既にjpgの場合はそのまま返す）"""
    ext = os.path.splitext(input_path)[1].lower()
    if ext in ['.jpg', '.jpeg']:
        return input_path, False
    
    try:
        img = Image.open(input_path).convert("RGB")
        temp_jpg = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
        img.save(temp_jpg.name, "JPEG")
        return temp_jpg.name, True
    except Exception as e:
        print(f"[!] Error converting {input_path} to JPG: {e}")
        return None, False

def main():
    parser = argparse.ArgumentParser(
        description='AI画像アップスケーラー v4 (Real-ESRGAN + SwinIR/AnimeSharp + OpenCV)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
処理フロー:
  1. Real-ESRGAN (Anime 6B) で4倍アップスケール（ベース作成）
  2. SwinIR または 4x-AnimeSharp で精緻化（重ねがけ）
  3. OpenCVによるエッジ調整（バイラテラルフィルタ + アンシャープマスキング）

例:
  python ai_upscaler4.py
  python ai_upscaler4.py --refine-method swinir
  python ai_upscaler4.py --device cpu
        """
    )
    parser.add_argument(
        '--refine-method',
        type=str,
        default='none',
        choices=['swinir', 'animesharp', 'none'],
        help='精緻化手法 (デフォルト: none)'
    )
    parser.add_argument(
        '--refine-strength',
        type=float,
        default=0.3,
        help='精緻化の強度 0.0-1.0 (デフォルト: 0.3)'
    )
    parser.add_argument(
        '--no-edge-refine',
        action='store_true',
        help='OpenCVエッジ調整を無効化'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='mps',
        choices=['mps', 'cuda', 'cpu'],
        help='使用デバイス (デフォルト: mps)'
    )
    parser.add_argument(
        '--input-dir',
        type=str,
        default='images',
        help='入力画像ディレクトリ (デフォルト: images)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output4',
        help='出力画像ディレクトリ (デフォルト: output4)'
    )
    
    args = parser.parse_args()
    
    # パス設定
    input_dir = args.input_dir
    output_dir = args.output_dir
    
    # 出力ディレクトリを作成
    os.makedirs(output_dir, exist_ok=True)
    
    # 全ての画像ファイルを取得
    image_files = []
    for pattern in ["*.jpg", "*.jpeg", "*.png", "*.webp"]:
        image_files.extend(glob.glob(os.path.join(input_dir, pattern)))
    
    if not image_files:
        print(f"[-] No image files (jpg/jpeg/png/webp) found in {input_dir}")
        return

    # エンジン起動
    print(f"[*] Device: {args.device}")
    print(f"[*] Refine Method: {args.refine_method}")
    print(f"[*] Refine Strength: {args.refine_strength}")
    print(f"[*] Edge Refinement: {not args.no_edge_refine}")
    print(f"[*] Processing {len(image_files)} images...")
    
    engine = AIUpscaleEngine4(
        device=args.device,
        refine_method=args.refine_method,
        refine_strength=args.refine_strength,
        edge_refine=not args.no_edge_refine
    )

    for img_path in image_files:
        filename = os.path.basename(img_path)
        name, ext = os.path.splitext(filename)
        
        print(f"\n[*] Processing: {filename}")
        
        # png/webpをjpgに変換（前処理）
        converted_path, is_temp = convert_to_jpg_if_needed(img_path)
        if converted_path is None:
            print(f"[!] Failed to convert {filename}")
            continue
        
        try:
            success, final_img = engine.run_pipeline(converted_path, None)
            
            if success and final_img is not None:
                save_path = os.path.join(output_dir, f"refined_{name}{ext}")
                cv2.imwrite(save_path, final_img)
                print(f"[+] Saved to: {save_path}")
            else:
                print(f"[!] Failed to process: {filename}")
        finally:
            # 一時ファイルを削除
            if is_temp and os.path.exists(converted_path):
                os.unlink(converted_path)

if __name__ == "__main__":
    main()

