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
from basicsr.archs.swinir_arch import SwinIR

class PixelArtUpscaler:
    def __init__(self, device='mps', method='swinir', scale=4, cugan_model='pro', cugan_scale=4):
        """
        Args:
            device: 使用デバイス ('mps', 'cuda', 'cpu')
            method: アップスケール手法 ('xbrz', 'hqnx', 'srmd', 'swinir', 'hybrid', 'cugan-pro')
            scale: スケール倍率 (2, 3, 4など)
            cugan_model: Real-CUGANモデルタイプ ('pro', 'standard')
            cugan_scale: Real-CUGANのスケール倍率 (2, 4)
        """
        self.device = self._get_device(device)
        self.method = method.lower()
        self.scale = scale
        self.cugan_model = cugan_model
        self.cugan_scale = cugan_scale
        
        # 手法に応じてモデルを初期化
        if self.method == 'swinir':
            print("[*] Initializing SwinIR-M model...")
            self.model = self._init_swinir()
            print("[*] SwinIR-M model loaded")
        elif self.method == 'srmd':
            print("[*] Initializing SRMD model...")
            self.model = self._init_srmd()
            print("[*] SRMD model loaded")
        elif self.method in ['hybrid', 'cugan-pro']:
            print("[*] Initializing Real-CUGAN model...")
            self.cugan_model_obj = self._init_cugan(cugan_model)
            print("[*] Real-CUGAN model loaded")
            self.model = None  # CUGANは別のオブジェクト
        else:
            # xBRZ/HQnXはモデル不要
            self.model = None
            self.cugan_model_obj = None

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

    def _init_swinir(self):
        """SwinIR-Mモデルの初期化"""
        window_size = 8
        model = SwinIR(
            upscale=self.scale,
            in_chans=3,
            img_size=64,
            window_size=window_size,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler='nearest+conv',
            resi_connection='1conv'
        )
        
        model_filename = '003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth'
        model_path = self._get_model_path(model_filename)
        
        # モデルをダウンロード（必要に応じて）
        if not os.path.exists(model_path):
            print(f"[*] Downloading SwinIR-M model...")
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
                raise RuntimeError(f"Failed to download SwinIR-M model. Please download manually.")
        
        # モデルの重みを読み込み
        print(f"[*] Loading SwinIR-M model weights from {model_path}...")
        pretrained_model = torch.load(model_path, map_location=self.device)
        
        if 'params_ema' in pretrained_model:
            model.load_state_dict(pretrained_model['params_ema'], strict=True)
        elif 'params' in pretrained_model:
            model.load_state_dict(pretrained_model['params'], strict=True)
        else:
            model.load_state_dict(pretrained_model, strict=True)
        
        model.eval()
        model = model.to(self.device)
        
        return model

    def _init_srmd(self):
        """SRMDモデルの初期化"""
        raise NotImplementedError("SRMD is not yet implemented. Please use --method swinir instead.")

    def _init_cugan(self, model_type='pro'):
        """Real-CUGANモデルの初期化"""
        # Real-CUGANはReal-ESRGANと同様の構造（RRDBNetベース）と仮定
        # 実際のモデルファイルとアーキテクチャは要確認
        from realesrgan import RealESRGANer
        from basicsr.archs.rrdbnet_arch import RRDBNet
        
        # Real-CUGANのモデルパス（要確認・調整）
        # 現時点ではReal-ESRGANを代替として使用
        # 実際のReal-CUGANモデルが利用可能になったら置き換え
        
        # スケールに応じてモデルを選択
        if self.cugan_scale == 2:
            # 2倍アップスケール用モデル
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
            model_path = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth'
        elif self.cugan_scale == 4:
            # 4倍アップスケール用モデル（アニメ専用）
            if model_type == 'pro':
                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
                model_path = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth'
            else:
                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
                model_path = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth'
        else:
            raise ValueError(f"Unsupported cugan_scale: {self.cugan_scale}. Supported values are 2 and 4.")
        
        # デバイス文字列を取得
        if isinstance(self.device, torch.device):
            # torch.device('mps') -> 'mps' に変換
            device_str = str(self.device).split(':')[0] if ':' in str(self.device) else str(self.device)
        else:
            device_str = self.device
        
        return RealESRGANer(
            scale=self.cugan_scale,
            model_path=model_path,
            model=model,
            tile=800,
            half=False,
            device=device_str
        )

    def _get_model_path(self, filename):
        """モデルファイルのパスを取得"""
        models_dir = os.path.join(os.path.dirname(__file__), 'models')
        os.makedirs(models_dir, exist_ok=True)
        return os.path.join(models_dir, filename)

    def _preprocess_image(self, img):
        """画像の前処理（OpenCV形式 -> Tensor）"""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(np.transpose(img_rgb, (2, 0, 1))).float()
        img_tensor = img_tensor.unsqueeze(0) / 255.0
        return img_tensor

    def _postprocess_image(self, output_tensor, original_h, original_w):
        """画像の後処理（Tensor -> OpenCV形式）"""
        _, _, h, w = output_tensor.shape
        output_tensor = output_tensor[:, :, :original_h * self.scale, :original_w * self.scale]
        
        output_np = output_tensor.squeeze(0).cpu().numpy()
        output_np = np.transpose(output_np, (1, 2, 0))
        output_np = np.clip(output_np * 255.0, 0, 255).astype(np.uint8)
        
        output_bgr = cv2.cvtColor(output_np, cv2.COLOR_RGB2BGR)
        return output_bgr

    def upscale_xbrz(self, img):
        """xBRZアルゴリズムでアップスケール（改善版：形状のベクター化、ジャギー除去）"""
        # xBRZはピクセルアート向けのエッジ保持スケーリング
        # 改善版：より強力なジャギー除去とベクター化
        h, w = img.shape[:2]
        new_h, new_w = h * self.scale, w * self.scale
        
        # Nearest neighborで拡大（ピクセルアートの特性を保持）
        upscaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        
        # エッジを滑らかにする（ジャギー除去）
        # バイラテラルフィルタでエッジを保持しながら平滑化（パラメータ調整）
        smoothed = cv2.bilateralFilter(upscaled, d=9, sigmaColor=75, sigmaSpace=75)
        
        # 元の画像とブレンド（エッジのシャープさを保持しつつ、ジャギーを除去）
        # ブレンド比率を調整して、より滑らかな結果を得る
        result = cv2.addWeighted(upscaled, 0.6, smoothed, 0.4, 0)
        
        return result

    def upscale_hqnx(self, img):
        """HQnXアルゴリズムでアップスケール（簡易実装）"""
        # HQnXはピクセルアート向けの高品質スケーリング
        # 簡易実装として、Lanczos補間 + エッジ強調を使用
        h, w = img.shape[:2]
        new_h, new_w = h * self.scale, w * self.scale
        
        # Lanczos補間で拡大（高品質な補間）
        upscaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # エッジ強調（アンシャープマスキング）
        gaussian = cv2.GaussianBlur(upscaled, (0, 0), 1.0)
        result = cv2.addWeighted(upscaled, 1.5, gaussian, -0.5, 0)
        
        return result

    def upscale_srmd(self, img):
        """SRMDでアップスケール"""
        raise NotImplementedError("SRMD is not yet implemented. Please use --method swinir instead.")

    def upscale_swinir(self, img):
        """SwinIR-Mでアップスケール"""
        original_h, original_w = img.shape[:2]
        
        # 前処理
        img_tensor = self._preprocess_image(img)
        img_tensor = img_tensor.to(self.device)
        
        # ウィンドウサイズの倍数にパディング
        window_size = 8
        _, _, h, w = img_tensor.shape
        mod_pad_h = (window_size - h % window_size) % window_size
        mod_pad_w = (window_size - w % window_size) % window_size
        img_tensor = F.pad(img_tensor, (0, mod_pad_w, 0, mod_pad_h), mode='reflect')
        
        # 推論
        with torch.no_grad():
            output_tensor = self.model(img_tensor)
        
        # 後処理
        output_img = self._postprocess_image(output_tensor, original_h, original_w)
        
        return output_img

    def _upscale_cugan(self, img):
        """Real-CUGANでアップスケール（高周波再描画、線の引き締め）"""
        if self.cugan_model_obj is None:
            raise RuntimeError("Real-CUGAN model is not initialized")
        
        # Real-CUGAN（RealESRGANer）でアップスケール
        output, _ = self.cugan_model_obj.enhance(img, outscale=self.cugan_scale)
        return output

    def _apply_unsharp_mask(self, img, radius=1.0, amount=1.5):
        """Unsharp Maskでマイクロコントラスト強調（精細感向上）"""
        # ガウシアンブラーでぼかし画像を作成
        gaussian = cv2.GaussianBlur(img, (0, 0), radius)
        
        # アンシャープマスキング（マイクロコントラスト強調）
        # amountを調整して精細感を向上
        result = cv2.addWeighted(img, 1.0 + amount, gaussian, -amount, 0)
        
        # クリッピング（0-255の範囲に収める）
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result

    def _upscale_hybrid(self, img):
        """ハイブリッド・アップスケーリング（xBRZ + HD縮小 + Real-CUGAN + Unsharp Mask）"""
        original_h, original_w = img.shape[:2]
        
        # 1. xBRZで形状をベクター化（ジャギー除去）
        print("  [Step 1/4] xBRZ: Vectorizing shape and removing jaggies...")
        xbrz_result = self.upscale_xbrz(img)
        xbrz_h, xbrz_w = xbrz_result.shape[:2]
        print(f"    xBRZ output: {xbrz_w}x{xbrz_h}")
        
        # 2. HDクラス解像度に縮小（アスペクト比保持）
        # HDクラス: 幅1280または1920程度（アスペクト比に応じて調整）
        # 元の画像がQVGA/VGAクラスなので、HDクラスに到達するための適切なサイズを計算
        target_width = 1280  # HDクラスの基準幅
        aspect_ratio = original_w / original_h
        target_height = int(target_width / aspect_ratio)
        
        # 8の倍数に調整（Real-CUGANの要件）
        target_height = (target_height // 8) * 8
        # アスペクト比を保持してtarget_widthを再計算（int型で計算）
        target_width = int(target_height * aspect_ratio)
        target_width = (target_width // 8) * 8
        
        # int型に変換（cv2.resizeの要件）
        target_width = int(target_width)
        target_height = int(target_height)
        
        print(f"  [Step 2/4] Resizing to HD class: {target_width}x{target_height} (aspect ratio preserved)...")
        hd_resized = cv2.resize(xbrz_result, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4)
        
        # 3. Real-CUGANで高周波再描画（線の引き締め）
        # 縮小したHDクラス画像に対してReal-CUGANで高精細化
        print("  [Step 3/4] Real-CUGAN: Redrawing high-frequency details on HD-class image...")
        cugan_result = self._upscale_cugan(hd_resized)
        cugan_h, cugan_w = cugan_result.shape[:2]
        print(f"    Real-CUGAN output: {cugan_w}x{cugan_h}")
        
        # 最終的なHDクラス解像度に調整（Real-CUGANで拡大された場合の調整）
        # 目標: 元の画像のアスペクト比を保ちながら、HDクラス解像度に到達
        final_width = target_width
        final_height = target_height
        
        # Real-CUGANで拡大された場合は、HDクラス解像度に調整
        if cugan_w > target_width or cugan_h > target_height:
            # アスペクト比を保持しながらHDクラス解像度に調整
            scale_w = target_width / cugan_w
            scale_h = target_height / cugan_h
            scale = min(scale_w, scale_h)
            final_width = int(cugan_w * scale)
            final_height = int(cugan_h * scale)
            # 8の倍数に調整
            final_height = (final_height // 8) * 8
            final_width = int(final_height * aspect_ratio)
            final_width = (final_width // 8) * 8
            
            # int型に変換（cv2.resizeの要件）
            final_width = int(final_width)
            final_height = int(final_height)
            
            cugan_result = cv2.resize(cugan_result, (final_width, final_height), interpolation=cv2.INTER_LANCZOS4)
            print(f"    Adjusted to HD class: {final_width}x{final_height}")
        
        # 4. Unsharp Maskでマイクロコントラスト強調（精細感向上）
        print("  [Step 4/4] Unsharp Mask: Enhancing micro-contrast...")
        final_result = self._apply_unsharp_mask(cugan_result, radius=1.0, amount=1.5)
        
        return final_result

    def _upscale_cugan_pro(self, img):
        """Real-CUGAN Proモデルで直接アップスケール（色の境界を強調）"""
        if self.cugan_model_obj is None:
            raise RuntimeError("Real-CUGAN model is not initialized")
        
        # Real-CUGAN Proで直接アップスケール
        output, _ = self.cugan_model_obj.enhance(img, outscale=self.cugan_scale)
        
        # 色の境界を強調するため、軽いUnsharp Maskを適用
        result = self._apply_unsharp_mask(output, radius=0.8, amount=1.2)
        
        return result

    def upscale(self, img):
        """選択された手法でアップスケール"""
        if self.method == 'xbrz':
            return self.upscale_xbrz(img)
        elif self.method == 'hqnx':
            return self.upscale_hqnx(img)
        elif self.method == 'srmd':
            return self.upscale_srmd(img)
        elif self.method == 'swinir':
            return self.upscale_swinir(img)
        elif self.method == 'hybrid':
            return self._upscale_hybrid(img)
        elif self.method == 'cugan-pro':
            return self._upscale_cugan_pro(img)
        else:
            raise ValueError(f"Unknown method: {self.method}")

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
            print(f"  [Info] Input size: {img.shape[1]}x{img.shape[0]}")
            final_img = self.upscale(img)
            print(f"  [Info] Output size: {final_img.shape[1]}x{final_img.shape[0]}")
            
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
        description='ピクセルアート用アップスケーラー',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
処理フロー:
  xBRZ / HQnX / SRMD / SwinIR-M / ハイブリッド / Real-CUGAN Pro でピクセルアートをアップスケール

使用手法:
  xbrz     - xBRZアルゴリズム（改善版、形状のベクター化、ジャギー除去）
  hqnx     - HQnXアルゴリズム（簡易実装、高品質補間）
  srmd     - SRMD（未実装）
  swinir   - SwinIR-M（Transformerベース）
  hybrid   - ハイブリッド（xBRZ + Real-CUGAN + Unsharp Mask、推奨）
  cugan-pro - Real-CUGAN Proモデル（色の境界を強調、直接適用）

例:
  python pixelArt_upscaler.py --method hybrid
  python pixelArt_upscaler.py --method cugan-pro --cugan-scale 4
  python pixelArt_upscaler.py --method hybrid --cugan-model pro --cugan-scale 2
        """
    )
    parser.add_argument(
        '--method',
        type=str,
        default='hybrid',
        choices=['xbrz', 'hqnx', 'srmd', 'swinir', 'hybrid', 'cugan-pro'],
        help='アップスケール手法 (デフォルト: hybrid)'
    )
    parser.add_argument(
        '--cugan-model',
        type=str,
        default='pro',
        choices=['pro', 'standard'],
        help='Real-CUGANモデルタイプ (デフォルト: pro)'
    )
    parser.add_argument(
        '--cugan-scale',
        type=int,
        default=4,
        choices=[2, 4],
        help='Real-CUGANのスケール倍率 (デフォルト: 4, 2倍または4倍)'
    )
    parser.add_argument(
        '--scale',
        type=int,
        default=4,
        choices=[2, 3, 4, 6],
        help='スケール倍率 (デフォルト: 4)'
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
        default='output_pixelArt',
        help='出力画像ディレクトリ (デフォルト: output_pixelArt)'
    )
    
    args = parser.parse_args()
    
    # スケール倍率の検証
    if args.method in ['swinir', 'srmd'] and args.scale != 4:
        print(f"[!] Warning: {args.method} currently only supports scale=4, using scale=4")
        args.scale = 4
    
    # Real-CUGANのスケール倍率を設定
    if args.method in ['hybrid', 'cugan-pro']:
        # ハイブリッド/Real-CUGAN Proの場合は、cugan_scaleを使用
        # 最終的なスケールは scale * cugan_scale になる可能性があるため、調整が必要
        pass
    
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
    print(f"[*] Method: {args.method}")
    print(f"[*] Scale: {args.scale}x")
    print(f"[*] Processing {len(image_files)} images...")
    
    engine = PixelArtUpscaler(
        device=args.device,
        method=args.method,
        scale=args.scale,
        cugan_model=args.cugan_model,
        cugan_scale=args.cugan_scale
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
                save_path = os.path.join(output_dir, f"{args.method}_{name}{ext}")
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

