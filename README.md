# AI画像アップスケーラー

このプロジェクトは、AI技術を使用して画像を高解像度化するツールです。2つの異なるアプローチを提供しています。

## 概要

- **ai_upscaler.py**: Real-ESRGAN + GFPGANを使用した従来型のアップスケーラー
- **ai_upscaler2.py**: Real-ESRGAN + Stable Diffusion ControlNet Tileを使用した最新のアップスケーラー
- **ai_upscaler3.py**: SwinIR Transformerベースのアップスケーラー
- **ai_upscaler4.py**: Real-ESRGAN + SwinIR/AnimeSharp + OpenCVエッジ調整による高品質アップスケーラー
- **pixelArt_upscaler.py**: ピクセルアート専用のアップスケーラー（xBRZ/HQnX/SRMD/SwinIR-M）

## システム要件

- Python 3.10以上
- macOS (M1/M2推奨) または Linux/Windows
- 十分なメモリ（推奨: 16GB以上）

## インストール

### 1. 仮想環境の作成と有効化

```bash
python3 -m venv venv
source venv/bin/activate  # macOS/Linux
# または
venv\Scripts\activate  # Windows
```

### 2. 依存関係のインストール

```bash
pip install torch torchvision
pip install opencv-python pillow
pip install realesrgan basicsr gfpgan
pip install diffusers transformers accelerate
```

## 使用方法

### ai_upscaler.py - 従来型アップスケーラー

Real-ESRGANとGFPGANを使用して画像をアップスケールします。顔検出機能により、顔を含む画像と含まない画像を自動的に判別します。

#### 基本的な使用方法

```bash
python ai_upscaler.py
```

#### オプション

- `--mode`: 処理モードを指定
  - `auto` (デフォルト): 顔検出時のみGFPGAN適用、顔なし時はanime_6Bモデル使用
  - `always`: 常にGFPGAN適用（Real-ESRGAN_x4plus使用）
  - `none`: GFPGANを適用しない（Real-ESRGAN_x4plus_anime_6B使用）

- `--device`: 使用デバイスを指定
  - `mps` (デフォルト): Apple Silicon (M1/M2)
  - `cuda`: NVIDIA GPU
  - `cpu`: CPU

- `--input-dir`: 入力画像ディレクトリ（デフォルト: `images`）
- `--output-dir`: 出力画像ディレクトリ（デフォルト: `output`）

#### 使用例

```bash
# 自動モードで実行
python ai_upscaler.py --mode auto

# 常にGFPGANを適用
python ai_upscaler.py --mode always

# GFPGANなし（アニメ・イラスト向け）
python ai_upscaler.py --mode none

# CPUで実行
python ai_upscaler.py --device cpu
```

#### 処理フロー

1. **Real-ESRGAN**: 4倍アップスケール + 構造復元
   - `auto`/`none`モード: RealESRGAN_x4plus_anime_6B（アニメ・イラスト向け）
   - `always`モード: RealESRGAN_x4plus（一般的な画像向け）

2. **GFPGAN** (モードに応じて): 顔・細部修復

#### 出力ファイル名

- `auto`モード: `hq_auto_{face|anime}_{元のファイル名}`
- `always`モード: `hq_always_face_{元のファイル名}`
- `none`モード: `hq_anime_{元のファイル名}`

---

### ai_upscaler2.py - ControlNet Tileアップスケーラー

Real-ESRGANとStable Diffusion ControlNet Tileを使用して画像をアップスケールします。元の画像の構造を保持しながら、質感を向上させます。

#### 基本的な使用方法

```bash
python ai_upscaler2.py
```

#### オプション

- `--denoising-strength`: Denoising Strength（描き込み強度）を指定
  - 範囲: 0.1〜0.3（デフォルト: 0.2）
  - 低い値: 元の画像の構造をより保持
  - 高い値: より多くの質感を追加

- `--device`: 使用デバイスを指定
  - `mps` (デフォルト): Apple Silicon (M1/M2)
  - `cuda`: NVIDIA GPU
  - `cpu`: CPU

- `--model-id`: Stable DiffusionモデルID（デフォルト: `runwayml/stable-diffusion-v1-5`）
- `--controlnet-model-id`: ControlNet TileモデルID（デフォルト: `lllyasviel/control_v11f1e_sd15_tile`）

- `--input-dir`: 入力画像ディレクトリ（デフォルト: `images`）
- `--output-dir`: 出力画像ディレクトリ（デフォルト: `output2`）

#### 使用例

```bash
# デフォルト設定で実行
python ai_upscaler2.py

# Denoising Strengthを調整
python ai_upscaler2.py --denoising-strength 0.15

# CPUで実行
python ai_upscaler2.py --device cpu

# カスタムモデルを使用
python ai_upscaler2.py --model-id "custom-model-id"
```

#### 処理フロー

1. **Real-ESRGAN**: RealESRGAN_x4plus_anime_6Bで4倍アップスケール
2. **Stable Diffusion ControlNet Tile**: 元の画像の構造を保持しながら質感を追加
   - ControlNet Tileにより、エッジやベクター感を保持
   - Denoising Strength 0.1-0.3で微細な調整が可能

#### 出力ファイル名

- `hq2_{元のファイル名}`

#### 初回実行時の注意

初回実行時、以下のモデルが自動的にダウンロードされます：

- Stable Diffusion v1.5: 約4GB
- ControlNet Tile: 約1.4GB

インターネット接続が必要です。ダウンロードには時間がかかる場合があります。

#### メモリ効率化

大解像度画像（4K/8K）の処理に対応するため、以下の最適化が有効になっています：

- **VAE Tiling**: 画像をタイル状に分割して処理
- **Attention Slicing**: メモリ使用量を削減

---

### ai_upscaler3.py - SwinIR Transformerアップスケーラー

SwinIR（Swin Transformer for Image Restoration）を使用したTransformerベースのアップスケーラーです。Real-ESRGANとは異なるアプローチで高品質なアップスケールを実現します。

#### 基本的な使用方法

```bash
python ai_upscaler3.py
```

#### オプション

- `--model-type`: モデルタイプを指定
  - `real_sr_medium` (デフォルト): Real-world SR Medium（メモリ効率重視、推奨）
  - `real_sr_large`: Real-world SR Large（高品質、メモリ使用量多）

- `--device`: 使用デバイスを指定
  - `mps` (デフォルト): Apple Silicon (M1/M2)
  - `cuda`: NVIDIA GPU
  - `cpu`: CPU

- `--input-dir`: 入力画像ディレクトリ（デフォルト: `images`）
- `--output-dir`: 出力画像ディレクトリ（デフォルト: `output3`）

#### 使用例

```bash
# デフォルト設定で実行（Mediumモデル）
python ai_upscaler3.py

# Largeモデルを使用
python ai_upscaler3.py --model-type real_sr_large

# CPUで実行
python ai_upscaler3.py --device cpu
```

#### 処理フロー

1. **SwinIR**: Swin Transformerベースのモデルで4倍アップスケール
   - Real-world SRモデルを使用（実写・アニメ両対応）

#### 出力ファイル名

- `swinir_{元のファイル名}`

#### 初回実行時の注意

初回実行時、SwinIRモデルが自動的にダウンロードされます（約100-200MB）。インターネット接続が必要です。

---

### ai_upscaler4.py - 高品質3段階アップスケーラー

Real-ESRGAN（Anime 6B）でベースを作成し、SwinIRまたは4x-AnimeSharpで精緻化、最後にOpenCVでエッジ調整を行う3段階のアップスケーラーです。AI特有のアーティファクトを避けつつ、高品質な結果を目指します。

#### 基本的な使用方法

```bash
python ai_upscaler4.py
```

#### オプション

- `--refine-method`: 精緻化手法を指定
  - `none` (デフォルト): 精緻化なし（Real-ESRGAN + OpenCVエッジ調整のみ）
  - `swinir`: SwinIRで精緻化
  - `animesharp`: 4x-AnimeSharpで精緻化（現在はSwinIRにフォールバック）

- `--refine-strength`: 精緻化の強度（0.0-1.0、デフォルト: 0.3）
  - 0.0: 精緻化無効
  - 1.0: 最大強度

- `--no-edge-refine`: OpenCVエッジ調整を無効化

- `--device`: 使用デバイスを指定
  - `mps` (デフォルト): Apple Silicon (M1/M2)
  - `cuda`: NVIDIA GPU
  - `cpu`: CPU

- `--input-dir`: 入力画像ディレクトリ（デフォルト: `images`）
- `--output-dir`: 出力画像ディレクトリ（デフォルト: `output4`）

#### 使用例

```bash
# デフォルト設定で実行（精緻化なし）
python ai_upscaler4.py

# SwinIRで精緻化
python ai_upscaler4.py --refine-method swinir

# 精緻化強度を調整
python ai_upscaler4.py --refine-method swinir --refine-strength 0.5

# エッジ調整を無効化
python ai_upscaler4.py --no-edge-refine
```

#### 処理フロー

1. **Real-ESRGAN (Anime 6B)**: 4倍アップスケール（ベース作成）
2. **SwinIR/4x-AnimeSharp** (オプション): 重ねがけによる精緻化
   - 既に4倍されている画像を1/4に縮小
   - SwinIRで4倍アップスケール
   - 元のサイズにリサイズ（精緻化効果）
3. **OpenCVエッジ調整**: バイラテラルフィルタ + アンシャープマスキング
   - AI特有のノイズを平滑化
   - エッジを強調

#### 出力ファイル名

- `refined_{元のファイル名}`

#### 初回実行時の注意

初回実行時、以下のモデルが自動的にダウンロードされます：

- Real-ESRGAN Anime 6B: 約17MB
- SwinIR（`--refine-method swinir`使用時）: 約100-200MB

インターネット接続が必要です。

---

### pixelArt_upscaler.py - ピクセルアート専用アップスケーラー

ピクセルアート画像に特化したアップスケーラーです。xBRZ、HQnX、SRMD、SwinIR-Mの各アルゴリズムを選択可能です。

#### 基本的な使用方法

```bash
python pixelArt_upscaler.py
```

#### オプション

- `--method`: アップスケール手法を指定
  - `swinir` (デフォルト): SwinIR-M（Transformerベース、推奨）
  - `xbrz`: xBRZアルゴリズム（簡易実装、エッジ保持）
  - `hqnx`: HQnXアルゴリズム（簡易実装、高品質補間）
  - `srmd`: SRMD（現在はSwinIR-Mにフォールバック）

- `--scale`: スケール倍率を指定
  - 2, 3, 4, 6（デフォルト: 4）
  - 注意: `swinir`と`srmd`は現在4倍のみ対応

- `--device`: 使用デバイスを指定
  - `mps` (デフォルト): Apple Silicon (M1/M2)
  - `cuda`: NVIDIA GPU
  - `cpu`: CPU

- `--input-dir`: 入力画像ディレクトリ（デフォルト: `images`）
- `--output-dir`: 出力画像ディレクトリ（デフォルト: `output_pixelArt`）

#### 使用例

```bash
# デフォルト設定で実行（SwinIR-M）
python pixelArt_upscaler.py

# xBRZで4倍にスケーリング
python pixelArt_upscaler.py --method xbrz --scale 4

# HQnXで3倍にスケーリング
python pixelArt_upscaler.py --method hqnx --scale 3

# CPUで実行
python pixelArt_upscaler.py --device cpu
```

#### 処理フロー

1. **選択された手法でアップスケール**:
   - **xBRZ**: Nearest neighbor + バイラテラルフィルタ（エッジ保持）
   - **HQnX**: Lanczos補間 + アンシャープマスキング（高品質補間）
   - **SRMD**: 現在はSwinIR-Mにフォールバック
   - **SwinIR-M**: Transformerベースの超解像モデル

#### 出力ファイル名

- `{method}_{元のファイル名}`（例: `swinir_1.jpg`, `xbrz_2.png`）

#### 初回実行時の注意

初回実行時、SwinIR-Mモデル（`--method swinir`使用時）が自動的にダウンロードされます（約100-200MB）。インターネット接続が必要です。

#### 注意事項

- xBRZ/HQnXは簡易実装のため、本家アルゴリズムとは異なる場合があります
- SRMDは現在SwinIR-Mにフォールバックしています
- ピクセルアートの特性（エッジのシャープさ、色の一貫性）を保持することを重視しています

## ディレクトリ構造

```
upscaler/
├── ai_upscaler.py          # 従来型アップスケーラー
├── ai_upscaler2.py         # ControlNet Tileアップスケーラー
├── ai_upscaler3.py         # SwinIR Transformerアップスケーラー
├── ai_upscaler4.py         # 高品質3段階アップスケーラー
├── pixelArt_upscaler.py    # ピクセルアート専用アップスケーラー
├── images/                  # 入力画像ディレクトリ
├── output/                  # ai_upscaler.pyの出力ディレクトリ
├── output2/                 # ai_upscaler2.pyの出力ディレクトリ
├── output3/                 # ai_upscaler3.pyの出力ディレクトリ
├── output4/                 # ai_upscaler4.pyの出力ディレクトリ
├── output_pixelArt/        # pixelArt_upscaler.pyの出力ディレクトリ
├── gfpgan/                  # GFPGANの重みファイル
├── models/                  # ダウンロードされたモデルファイル
└── README.md                # このファイル
```

## 対応画像形式

- JPEG (.jpg, .jpeg)
- PNG (.png)
- WebP (.webp)

## 使い分けの目安

### ai_upscaler.py を選ぶ場合

- 顔を含む画像の処理に最適化したい
- 処理速度を重視する
- シンプルなワークフローを好む
- アニメ・イラスト画像を多く処理する

### ai_upscaler2.py を選ぶ場合

- 元の画像の構造を厳密に保持したい
- 質感の向上を重視する
- エッジやベクター感を保持したい
- Stable Diffusionによる質感追加を試したい

### ai_upscaler3.py を選ぶ場合

- Transformerベースの最新手法を試したい
- Real-ESRGANとは異なるアプローチを試したい
- シンプルな1段階処理を好む
- メモリ効率を重視する（Mediumモデル）

### ai_upscaler4.py を選ぶ場合

- AI特有のアーティファクトを避けたい
- 最高品質の結果を求めている
- 3段階の精緻な処理を望む
- エッジ調整による最終仕上げを重視する

### pixelArt_upscaler.py を選ぶ場合

- ピクセルアート画像を処理したい
- エッジのシャープさを保持したい
- ピクセルアート特有の特性を維持したい
- 複数のアルゴリズムを試して比較したい

## トラブルシューティング

### メモリ不足エラー

- `--device cpu`を使用してCPUで実行
- 画像サイズを小さくする
- バッチ処理を避け、1枚ずつ処理

### モデルのダウンロードエラー

- インターネット接続を確認
- Hugging Faceのアクセストークンが必要な場合があります
- プロキシ設定を確認

### Mac M1での問題

- MPSデバイスが使用できない場合、`--device cpu`を使用
- float32を使用しているため、メモリ使用量が多めです

## ライセンス

このプロジェクトで使用している各ライブラリのライセンスに従います。

## 参考リンク

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- [GFPGAN](https://github.com/TencentARC/GFPGAN)
- [Stable Diffusion](https://huggingface.co/runwayml/stable-diffusion-v1-5)
- [ControlNet](https://huggingface.co/lllyasviel/control_v11f1e_sd15_tile)
- [SwinIR](https://github.com/JingyunLiang/SwinIR)

