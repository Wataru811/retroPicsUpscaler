import sys
import ssl
import torchvision.transforms.functional

# SSL証明書の検証を無効化（macOSでの証明書エラー回避）
ssl._create_default_https_context = ssl._create_unverified_context

# --- メンテナンス可能な実行時パッチ ---
# basicsrが探しているが存在しない場所を、正しい場所へ転送します
try:
    import torchvision.transforms.functional_tensor
except ImportError:
    # 存在しないモジュールを偽造し、必要な関数を現在のtorchvisionから割り当てます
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
import numpy as np
from PIL import Image
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from diffusers import StableDiffusionControlNetImg2ImgPipeline, ControlNetModel

class AIUpscaleEngine2:
    def __init__(self, device='mps', denoising_strength=0.2, model_id='runwayml/stable-diffusion-v1-5', controlnet_model_id='lllyasviel/control_v11f1e_sd15_tile', max_size=2048):
        """
        Args:
            device: 使用デバイス ('mps', 'cuda', 'cpu')
            denoising_strength: Denoising Strength (描き込み強度) 0.1〜0.3
            model_id: Stable DiffusionモデルID
            controlnet_model_id: ControlNet TileモデルID
            max_size: Stable Diffusion処理時の最大画像サイズ（デフォルト: 2048）
        """
        self.device = device
        self.denoising_strength = denoising_strength
        self.max_size = max_size
        
        # Real-ESRGAN初期化
        self.upsampler = self._init_realesrgan()
        
        # Stable Diffusion ControlNet img2img初期化
        print("[*] Loading ControlNet Tile model...")
        self.controlnet = self._init_controlnet(controlnet_model_id)
        print("[*] Loading Stable Diffusion model...")
        self.sd_pipe = self._init_stable_diffusion(model_id)
        print("[*] Models loaded")

    def _init_realesrgan(self):
        """第1段階：Real-ESRGAN (4倍拡大 + 構造復元) - RealESRGAN_x4plus_anime_6B"""
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
        model_path = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth'
        
        return RealESRGANer(
            scale=4,
            model_path=model_path,
            model=model,
            tile=800,
            half=False,  # 精度優先（文字のジャギーを防ぐ）
            device=self.device
        )

    def _init_controlnet(self, controlnet_model_id):
        """ControlNet Tile初期化"""
        # Mac M1のMPSデバイス用にtorch_dtypeを設定
        if self.device == 'mps':
            torch_dtype = torch.float32
        else:
            torch_dtype = torch.float16 if self.device == 'cuda' else torch.float32
        
        controlnet = ControlNetModel.from_pretrained(
            controlnet_model_id,
            torch_dtype=torch_dtype
        )
        return controlnet

    def _init_stable_diffusion(self, model_id):
        """第2段階：Stable Diffusion ControlNet img2img初期化"""
        # Mac M1のMPSデバイス用にtorch_dtypeを設定
        if self.device == 'mps':
            # MPSではfloat32を使用（float16のサポートが限定的）
            torch_dtype = torch.float32
        else:
            torch_dtype = torch.float16 if self.device == 'cuda' else torch.float32
        
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            model_id,
            controlnet=self.controlnet,
            torch_dtype=torch_dtype,
            safety_checker=None,  # 高速化のため無効化（必要に応じて有効化可能）
            requires_safety_checker=False
        )
        
        # デバイスに移動
        pipe = pipe.to(self.device)
        
        # メモリ効率化のための設定（Tiled Diffusion）
        # VAE tiling: 大解像度画像をタイル状に分割して処理
        if hasattr(pipe.vae, 'enable_tiling'):
            pipe.vae.enable_tiling()
        elif hasattr(pipe, 'enable_vae_tiling'):
            pipe.enable_vae_tiling()
        
        # Attention slicing: メモリ使用量を削減（最大効率）
        pipe.enable_attention_slicing("max")
        
        # CPU offload（大画像処理時は有効化）
        if self.device == 'cpu':
            pipe.enable_sequential_cpu_offload()
        
        return pipe

    def _stage_1_realesrgan_upscale(self, img):
        """Stage 1: Real-ESRGANで4倍アップスケール"""
        output, _ = self.upsampler.enhance(img, outscale=4)
        return output

    def _resize_image_to_max_size(self, pil_image, max_size):
        """画像を指定サイズ以下にリサイズ（アスペクト比保持）"""
        width, height = pil_image.size
        max_dim = max(width, height)
        
        if max_dim <= max_size:
            return pil_image, False  # リサイズ不要
        
        # アスペクト比を保持してリサイズ
        if width > height:
            new_width = max_size
            new_height = int(height * (max_size / width))
        else:
            new_height = max_size
            new_width = int(width * (max_size / height))
        
        # 8の倍数に調整（Stable Diffusionの要件）
        new_width = (new_width // 8) * 8
        new_height = (new_height // 8) * 8
        
        resized_image = pil_image.resize((new_width, new_height), Image.LANCZOS)
        return resized_image, True

    def _stage_2_stable_diffusion_enhance(self, img, retry_with_smaller_size=False):
        """Stage 2: Stable Diffusion ControlNet Tile img2imgで質感追加
        
        Args:
            img: 入力画像（OpenCV形式）
            retry_with_smaller_size: リトライ時はTrue（サイズを25%小さく）
        
        Returns:
            output_bgr: 処理後の画像（OpenCV形式）
        """
        # OpenCV (BGR) から PIL (RGB) に変換
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(img_rgb)
        
        # リトライ時はサイズを25%小さく（2048 -> 1536）
        current_max_size = int(self.max_size * 0.75) if retry_with_smaller_size else self.max_size
        
        if retry_with_smaller_size:
            print(f"  [Retry] Using smaller size: {current_max_size}px (25% reduction)")
        
        # 画像サイズを確認し、大きすぎる場合はリサイズ
        pil_image, was_resized = self._resize_image_to_max_size(pil_image, current_max_size)
        
        if was_resized and not retry_with_smaller_size:
            print(f"  [Warning] Image size exceeds max_size ({self.max_size})")
            print(f"  [Info] Resized to {pil_image.size[0]}x{pil_image.size[1]}")
        
        # ControlNet Tile用: 元画像をcontrol_imageとして使用（構造を保持）
        control_image = pil_image
        
        # プロンプト: 質感向上のための最小限のプロンプト
        prompt = "high quality, detailed, sharp, enhanced texture"
        negative_prompt = "blurry, low quality, artifacts, distortion"
        
        # ControlNet img2img実行
        with torch.no_grad():
            result = self.sd_pipe(
                prompt=prompt,
                image=pil_image,
                control_image=control_image,
                strength=self.denoising_strength,
                guidance_scale=7.5,
                num_inference_steps=30,  # ControlNet Tileでは少し多めのステップ数が推奨
                negative_prompt=negative_prompt,
                controlnet_conditioning_scale=1.0,  # ControlNetの強度（1.0が標準）
                guess_mode=False  # ControlNet Tileでは通常False
            )
        
        # PILからnumpy配列に変換
        output_pil = result.images[0]
        output_np = np.array(output_pil)
        
        # RGBからBGRに変換してOpenCV形式に
        output_bgr = cv2.cvtColor(output_np, cv2.COLOR_RGB2BGR)
        
        return output_bgr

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
            # Stage 1: Real-ESRGANでアップスケール
            print("  [Stage 1] Real-ESRGAN upscaling...")
            img_s1 = self._stage_1_realesrgan_upscale(img)
            print(f"  [Stage 1] Complete: {img_s1.shape[1]}x{img_s1.shape[0]}")
            
            # Stage 2: Stable Diffusion img2imgで質感追加
            print("  [Stage 2] Stable Diffusion enhancement...")
            try:
                final_img = self._stage_2_stable_diffusion_enhance(img_s1, retry_with_smaller_size=False)
                print(f"  [Stage 2] Complete: {final_img.shape[1]}x{final_img.shape[0]}")
            except RuntimeError as e:
                # バッファエラーの場合、サイズを25%小さくしてリトライ（1回のみ）
                error_msg = str(e)
                if "Invalid buffer size" in error_msg or "buffer" in error_msg.lower():
                    print(f"  [Error] Buffer error detected: {error_msg}")
                    print(f"  [Retry] Retrying with 25% smaller size...")
                    final_img = self._stage_2_stable_diffusion_enhance(img_s1, retry_with_smaller_size=True)
                    print(f"  [Stage 2] Complete (retry): {final_img.shape[1]}x{final_img.shape[0]}")
                else:
                    raise  # バッファエラー以外は再スロー
            
            if output_path:
                cv2.imwrite(output_path, final_img)
            return True, final_img
        except Exception as e:
            print(f"[!] Pipeline Error on {input_path}: {e}")
            import traceback
            traceback.print_exc()
            return False, None

def convert_to_jpg_if_needed(input_path):
    """png/webpをjpgに変換（既にjpgの場合はそのまま返す）
    
    Args:
        input_path: 入力画像パス
    
    Returns:
        tuple: (converted_path: str, is_temp: bool)
            converted_path: 変換後のjpgパス（元がjpgの場合は元のパス）
            is_temp: 一時ファイルかどうか（削除が必要かどうか）
    """
    ext = os.path.splitext(input_path)[1].lower()
    if ext in ['.jpg', '.jpeg']:
        return input_path, False
    
    try:
        # PILで画像を開いてRGBに変換
        img = Image.open(input_path).convert("RGB")
        # 一時ファイルにjpgとして保存
        temp_jpg = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
        img.save(temp_jpg.name, "JPEG")
        return temp_jpg.name, True
    except Exception as e:
        print(f"[!] Error converting {input_path} to JPG: {e}")
        return None, False

def main():
    parser = argparse.ArgumentParser(
        description='AI画像アップスケーラー v2 (Real-ESRGAN + Stable Diffusion img2img)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
処理フロー:
  1. Real-ESRGAN (RealESRGAN_x4plus_anime_6B) で4倍アップスケール
  2. Stable Diffusion ControlNet Tile img2img で質感追加

例:
  python ai_upscaler2.py
  python ai_upscaler2.py --denoising-strength 0.15
  python ai_upscaler2.py --device cpu
        """
    )
    parser.add_argument(
        '--denoising-strength',
        type=float,
        default=0.2,
        help='Denoising Strength (描き込み強度) 0.1〜0.3 (デフォルト: 0.2)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='mps',
        choices=['mps', 'cuda', 'cpu'],
        help='使用デバイス (デフォルト: mps)'
    )
    parser.add_argument(
        '--model-id',
        type=str,
        default='runwayml/stable-diffusion-v1-5',
        help='Stable DiffusionモデルID (デフォルト: runwayml/stable-diffusion-v1-5)'
    )
    parser.add_argument(
        '--controlnet-model-id',
        type=str,
        default='lllyasviel/control_v11f1e_sd15_tile',
        help='ControlNet TileモデルID (デフォルト: lllyasviel/control_v11f1e_sd15_tile)'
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
        default='output2',
        help='出力画像ディレクトリ (デフォルト: output2)'
    )
    parser.add_argument(
        '--max-size',
        type=int,
        default=2048,
        help='Stable Diffusion処理時の最大画像サイズ (デフォルト: 2048)'
    )
    
    args = parser.parse_args()
    
    # Denoising Strengthの検証
    if args.denoising_strength < 0.1 or args.denoising_strength > 0.3:
        print("[!] Warning: denoising_strength should be between 0.1 and 0.3")
        print(f"[!] Using provided value: {args.denoising_strength}")
    
    # パス設定
    input_dir = args.input_dir
    output_dir = args.output_dir
    
    # 出力ディレクトリを作成
    os.makedirs(output_dir, exist_ok=True)
    
    # 全ての画像ファイルを取得（jpg, jpeg, png, webp）
    image_files = []
    for pattern in ["*.jpg", "*.jpeg", "*.png", "*.webp"]:
        image_files.extend(glob.glob(os.path.join(input_dir, pattern)))
    
    if not image_files:
        print(f"[-] No image files (jpg/jpeg/png/webp) found in {input_dir}")
        return

    # エンジン起動
    print(f"[*] Device: {args.device}")
    print(f"[*] Denoising Strength: {args.denoising_strength}")
    print(f"[*] Model ID: {args.model_id}")
    print(f"[*] ControlNet Model ID: {args.controlnet_model_id}")
    print(f"[*] Processing {len(image_files)} images...")
    
    engine = AIUpscaleEngine2(
        device=args.device,
        denoising_strength=args.denoising_strength,
        model_id=args.model_id,
        controlnet_model_id=args.controlnet_model_id,
        max_size=args.max_size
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
                save_path = os.path.join(output_dir, f"hq2_{name}{ext}")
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

