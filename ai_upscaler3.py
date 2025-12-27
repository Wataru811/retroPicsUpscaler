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

class AIUpscaleEngine3:
    def __init__(self, device='mps', model_type='real_sr_medium'):
        """
        Args:
            device: 使用デバイス ('mps', 'cuda', 'cpu')
            model_type: モデルタイプ ('real_sr_large', 'real_sr_medium')
        """
        self.device = self._get_device(device)
        self.model_type = model_type
        self.window_size = 8
        self.scale = 4
        
        # モデル初期化
        print("[*] Initializing SwinIR model...")
        self.model = self._init_model()
        print("[*] SwinIR model loaded")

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

    def _init_model(self):
        """SwinIRモデルの初期化"""
        if self.model_type == 'real_sr_large':
            # Real-world SR Large model
            model = SwinIR(
                upscale=self.scale,
                in_chans=3,
                img_size=64,
                window_size=self.window_size,
                img_range=1.0,
                depths=[6, 6, 6, 6, 6, 6, 6, 6, 6],
                embed_dim=180,
                num_heads=[6, 6, 6, 6, 6, 6, 6, 6, 6],
                mlp_ratio=2,
                upsampler='nearest+conv',
                resi_connection='1conv'
            )
            model_filename = '003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth'
            # 正しいファイル名を試す（DFOWMFCとDFOの両方）
            model_urls = [
                'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth',
                'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-L_x4_GAN.pth',
                'https://huggingface.co/spaces/akhaliq/SwinIR/resolve/main/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth'
            ]
        else:  # real_sr_medium
            # Real-world SR Medium model
            model = SwinIR(
                upscale=self.scale,
                in_chans=3,
                img_size=64,
                window_size=self.window_size,
                img_range=1.0,
                depths=[6, 6, 6, 6, 6, 6],
                embed_dim=180,
                num_heads=[6, 6, 6, 6, 6, 6],
                mlp_ratio=2,
                upsampler='nearest+conv',
                resi_connection='1conv'
            )
            model_filename = '003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth'
            # 正しいファイル名を試す（DFOが正しい可能性が高い）
            model_urls = [
                'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth',
                'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-M_x4_GAN.pth',
                'https://huggingface.co/spaces/akhaliq/SwinIR/resolve/main/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth'
            ]
        
        model_path = self._get_model_path(model_filename)
        
        # モデルをダウンロード（必要に応じて）
        if not os.path.exists(model_path):
            print(f"[*] Downloading model...")
            # 複数のURLを試す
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
                    # ダウンロード成功
                    if os.path.exists(downloaded_path):
                        model_path = downloaded_path
                        downloaded = True
                        break
                except Exception as e:
                    print(f"[!] Failed: {e}")
                    continue
            
            if not downloaded:
                raise RuntimeError(f"Failed to download model from all URLs. Please download manually from: {model_urls[0]}")
        
        # モデルの重みを読み込み
        print(f"[*] Loading model weights from {model_path}...")
        pretrained_model = torch.load(model_path, map_location=self.device)
        
        # 重みのキーを確認して適切に読み込む
        if 'params_ema' in pretrained_model:
            model.load_state_dict(pretrained_model['params_ema'], strict=True)
        elif 'params' in pretrained_model:
            model.load_state_dict(pretrained_model['params'], strict=True)
        else:
            model.load_state_dict(pretrained_model, strict=True)
        
        model.eval()
        model = model.to(self.device)
        
        return model

    def _get_model_path(self, filename):
        """モデルファイルのパスを取得"""
        models_dir = os.path.join(os.path.dirname(__file__), 'models')
        os.makedirs(models_dir, exist_ok=True)
        return os.path.join(models_dir, filename)

    def _download_model(self, url, path):
        """モデルをダウンロード"""
        import urllib.request
        from tqdm import tqdm
        
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(downloaded * 100.0 / total_size, 100.0)
                print(f"\r[*] Downloading: {percent:.1f}%", end='', flush=True)
        
        try:
            urllib.request.urlretrieve(url, path, reporthook=show_progress)
            print(f"\n[+] Model downloaded to {path}")
        except Exception as e:
            print(f"\n[!] Error downloading model: {e}")
            raise

    def _preprocess_image(self, img):
        """画像の前処理（OpenCV形式 -> Tensor）"""
        # BGR -> RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # numpy -> tensor
        img_tensor = torch.from_numpy(np.transpose(img_rgb, (2, 0, 1))).float()
        img_tensor = img_tensor.unsqueeze(0) / 255.0  # [1, 3, H, W], 0-1範囲
        
        return img_tensor

    def _postprocess_image(self, output_tensor, original_h, original_w):
        """画像の後処理（Tensor -> OpenCV形式）"""
        # パディングを除去
        _, _, h, w = output_tensor.shape
        output_tensor = output_tensor[:, :, :original_h * self.scale, :original_w * self.scale]
        
        # tensor -> numpy
        output_np = output_tensor.squeeze(0).cpu().numpy()
        output_np = np.transpose(output_np, (1, 2, 0))  # [H, W, 3]
        output_np = np.clip(output_np * 255.0, 0, 255).astype(np.uint8)
        
        # RGB -> BGR
        output_bgr = cv2.cvtColor(output_np, cv2.COLOR_RGB2BGR)
        
        return output_bgr

    def upscale(self, img):
        """画像を4倍アップスケール"""
        original_h, original_w = img.shape[:2]
        
        # 前処理
        img_tensor = self._preprocess_image(img)
        img_tensor = img_tensor.to(self.device)
        
        # ウィンドウサイズの倍数にパディング
        _, _, h, w = img_tensor.shape
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        img_tensor = F.pad(img_tensor, (0, mod_pad_w, 0, mod_pad_h), mode='reflect')
        
        # 推論
        with torch.no_grad():
            output_tensor = self.model(img_tensor)
        
        # 後処理
        output_img = self._postprocess_image(output_tensor, original_h, original_w)
        
        return output_img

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
        description='AI画像アップスケーラー v3 (SwinIR Transformer-based)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
処理フロー:
  SwinIR (Swin Transformer for Image Restoration) で4倍アップスケール

モデルタイプ:
  real_sr_medium - Real-world SR Medium (メモリ効率重視、推奨)
  real_sr_large  - Real-world SR Large (高品質、メモリ使用量多)

例:
  python ai_upscaler3.py
  python ai_upscaler3.py --model-type real_sr_large
  python ai_upscaler3.py --device cpu
        """
    )
    parser.add_argument(
        '--model-type',
        type=str,
        default='real_sr_medium',
        choices=['real_sr_large', 'real_sr_medium'],
        help='モデルタイプ (デフォルト: real_sr_medium)'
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
        default='output3',
        help='出力画像ディレクトリ (デフォルト: output3)'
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
    print(f"[*] Model Type: {args.model_type}")
    print(f"[*] Processing {len(image_files)} images...")
    
    engine = AIUpscaleEngine3(
        device=args.device,
        model_type=args.model_type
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
                save_path = os.path.join(output_dir, f"swinir_{name}{ext}")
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

