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
#import torch
from PIL import Image
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from gfpgan.utils import GFPGANer

class AIUpscaleEngine:
    def __init__(self, device='mps', mode='auto'):
        """
        Args:
            device: 使用デバイス ('mps', 'cuda', 'cpu')
            mode: 処理モード
                - 'auto': 顔検出時のみGFPGAN適用、顔なし時はanime_6Bモデル使用
                - 'always': 常にGFPGAN適用（Real-ESRGAN_x4plus使用）
                - 'none': GFPGANを適用しない（Real-ESRGAN_x4plus_anime_6B使用）
        """
        self.device = device
        self.mode = mode
        self.use_anime_model = (mode == 'none' or mode == 'auto')
        self.upsampler = self._init_realesrgan(use_anime_model=self.use_anime_model)
        if mode != 'none':
            self.face_enhancer = self._init_gfpgan()
        else:
            self.face_enhancer = None

    def _init_realesrgan(self, use_anime_model=False):
        """第1段階：Real-ESRGAN (4倍拡大 + 構造復元)"""
        if use_anime_model:
            # RealESRGAN_x4plus_anime_6B: アニメ・イラスト向け、文字のジャギーを防ぐ
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
            model_path = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth'
        else:
            # RealESRGAN_x4plus: 一般的な画像向け
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            model_path = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'
        
        return RealESRGANer(
            scale=4,
            model_path=model_path,
            model=model,
            tile=800,
            half=False,  # 精度優先（文字のジャギーを防ぐ）
            device=self.device
        )

    def _init_gfpgan(self):
        """第2段階：GFPGAN (顔・細部修復)"""
        return GFPGANer(
            model_path='https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth',
            upscale=1, arch='clean', channel_multiplier=2, device=self.device
        )

    def _stage_1_structural_upscale(self, img):
        """構造を復元しながら4倍に拡大"""
        output, _ = self.upsampler.enhance(img, outscale=4)
        return output

    def _has_face(self, img):
        """画像に顔が含まれているか検出（精度向上のためパラメータ調整）"""
        if self.face_enhancer is None:
            return False
        self.face_enhancer.face_helper.clean_all()
        self.face_enhancer.face_helper.read_image(img)
        
        # 精度向上のためのパラメータ調整:
        # 1. eye_dist_threshold=None: 目の距離によるフィルタリングを無効化（小さな顔や横顔も検出）
        # 2. resize=512: 画像を512pxにリサイズしてから検出（検出精度向上）
        # 3. 元のdetect_facesのconf_threshold=0.97を下げることはできないが、
        #    eye_dist_thresholdをNoneにすることでより多くの顔を検出可能
        num_faces = self.face_enhancer.face_helper.get_face_landmarks_5(
            only_center_face=False,
            eye_dist_threshold=None,  # フィルタリングを無効化して精度向上
            resize=512  # 検出精度向上のためリサイズ
        )
        # det_facesの長さをチェック（get_face_landmarks_5の戻り値も確認）
        has_face = num_faces > 0 or len(self.face_enhancer.face_helper.det_faces) > 0
        # デバッグ出力
        print(f"  [DEBUG] Face detection: num_faces={num_faces}, det_faces={len(self.face_enhancer.face_helper.det_faces)}, has_face={has_face}")
        return has_face

    def _stage_2_detail_enhancement(self, img, has_face_pre=False):
        """顔立ちとテクスチャを精密に描き直す
        
        Args:
            img: アップスケール後の画像
            has_face_pre: 元画像で顔が検出されたかどうか（autoモード用）
        """
        if self.face_enhancer is None:
            return img, 'anime'  # GFPGANなし = anime_6Bモデル使用
        
        if self.mode == 'auto':
            # 元画像で顔が検出されていない場合は、anime_6Bモデルの結果をそのまま返す
            if not has_face_pre:
                return img, 'anime'  # 顔なし = anime_6Bモデル使用
            
            # 元画像で顔が検出された場合のみGFPGANを適用
            _, _, output = self.face_enhancer.enhance(
                img, has_aligned=False, only_center_face=False, paste_back=True
            )
            return output, 'face'  # GFPGAN適用 = 顔処理あり
        
        # alwaysモード: 常にGFPGAN適用
        _, _, output = self.face_enhancer.enhance(
            img, has_aligned=False, only_center_face=False, paste_back=True
        )
        return output, 'face'  # GFPGAN適用 = 顔処理あり

    def run_pipeline(self, input_path, output_path=None):
        """一連の処理を実行し保存する
        
        Args:
            input_path: 入力画像パス
            output_path: 出力画像パス（Noneの場合は保存しない）
        
        Returns:
            tuple: (success: bool, final_img: np.ndarray or None, sub_mode: str or None)
                sub_mode: 'face' (GFPGAN適用) または 'anime' (anime_6Bモデルのみ)
        """
        img = cv2.imread(input_path)
        if img is None:
            print(f"[!] Error: Could not read {input_path}")
            return False, None, None

        try:
            # autoモードの場合、元画像で事前に顔検出を行う（アップスケール後の画像は大きすぎる可能性がある）
            has_face_pre = False
            if self.mode == 'auto' and self.face_enhancer is not None:
                has_face_pre = self._has_face(img)
                print(f"  [DEBUG] Pre-detection on original image: has_face={has_face_pre}")
            
            # Stage 1: Real-ESRGANでアップスケール
            img_s1 = self._stage_1_structural_upscale(img)
            # Stage 2: GFPGANで顔修復（モードに応じて）
            # has_face_preを渡して、再検出をスキップ
            final_img, sub_mode = self._stage_2_detail_enhancement(img_s1, has_face_pre=has_face_pre)
            
            if output_path:
                cv2.imwrite(output_path, final_img)
            return True, final_img, sub_mode
        except Exception as e:
            print(f"[!] Pipeline Error on {input_path}: {e}")
            return False, None, None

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
        description='AI画像アップスケーラー',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
処理モード:
  auto   - 顔検出時のみGFPGAN適用（幾何学模様・文字の変形を抑制）
  always - 常にGFPGAN適用（従来の動作）
  none   - GFPGANを適用しない（Real-ESRGANのみ）

例:
  python ai_upscaler.py --mode auto
  python ai_upscaler.py --mode always
  python ai_upscaler.py --mode none
        """
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['auto', 'always', 'none'],
        default='auto',
        help='処理モード: auto (顔検出時のみGFPGAN), always (常にGFPGAN), none (GFPGANなし)'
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
        default='output',
        help='出力画像ディレクトリ (デフォルト: output)'
    )
    
    args = parser.parse_args()
    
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
    engine = AIUpscaleEngine(device=args.device, mode=args.mode)
    mode_name = {
        'auto': '自動（顔検出時のみGFPGAN、顔なし時はanime_6B）',
        'always': '常にGFPGAN適用（Real-ESRGAN_x4plus）',
        'none': 'GFPGANなし（Real-ESRGAN_x4plus_anime_6B）'
    }[args.mode]
    print(f"[*] Mode: {mode_name}")
    print(f"[*] Device: {args.device}")
    print(f"[*] Processing {len(image_files)} images...")

    for img_path in image_files:
        filename = os.path.basename(img_path)
        name, ext = os.path.splitext(filename)
        
        print(f"[*] Processing: {filename}")
        
        # png/webpをjpgに変換（前処理）
        converted_path, is_temp = convert_to_jpg_if_needed(img_path)
        if converted_path is None:
            print(f"[!] Failed to convert {filename}")
            continue
        
        try:
            success, final_img, sub_mode = engine.run_pipeline(converted_path, None)
            
            if success and final_img is not None:
                # 処理モードに応じた出力ファイル名を生成
                if args.mode == 'auto':
                    prefix = f'hq_auto_{sub_mode}'  # hq_auto_face または hq_auto_anime
                elif args.mode == 'always':
                    prefix = 'hq_always_face'  # 常にGFPGAN適用
                else:  # none
                    prefix = 'hq_anime'  # anime_6Bモデルのみ
                
                save_path = os.path.join(output_dir, f"{prefix}_{name}{ext}")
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