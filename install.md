# インストール・セットアップマニュアル

このドキュメントでは、venvを使用した環境設定から実行までの詳細な手順を説明します。

## 目次

1. [前提条件](#前提条件)
2. [仮想環境の作成](#仮想環境の作成)
3. [依存関係のインストール](#依存関係のインストール)
4. [動作確認](#動作確認)
5. [実行方法](#実行方法)
6. [トラブルシューティング](#トラブルシューティング)

---

## 前提条件

### 必要なソフトウェア

- **Python 3.10以上**がインストールされていること
- **pip**が利用可能であること
- **インターネット接続**（モデルのダウンロードに必要）

### Pythonのバージョン確認

ターミナル（コマンドプロンプト）で以下のコマンドを実行して、Pythonのバージョンを確認します：

```bash
python3 --version
# または
python --version
```

**出力例:**
```
Python 3.10.9
```

Python 3.10以上がインストールされていない場合は、[Python公式サイト](https://www.python.org/downloads/)からダウンロードしてインストールしてください。

### プロジェクトディレクトリへの移動

プロジェクトのルートディレクトリに移動します：

```bash
cd /Volumes/ASMB-2TB/dev/upscaler
# または、プロジェクトのパスに応じて変更
```

---

## 仮想環境の作成

### 1. 仮想環境の作成

プロジェクトディレクトリで、以下のコマンドを実行して仮想環境を作成します：

```bash
python3 -m venv venv
```

**実行結果:**
- `venv`という名前のディレクトリが作成されます
- このディレクトリ内に独立したPython環境が構築されます

### 2. 仮想環境の有効化

#### macOS / Linux の場合

```bash
source venv/bin/activate
```

#### Windows の場合

```bash
venv\Scripts\activate
```

**成功時の表示:**
プロンプトの先頭に`(venv)`が表示されます：

```bash
(venv) user@hostname:~/upscaler$
```

### 3. 仮想環境の確認

仮想環境が正しく有効化されているか確認します：

```bash
which python
# macOS/Linuxの場合

# または

where python
# Windowsの場合
```

**出力例（macOS/Linux）:**
```
/Volumes/ASMB-2TB/dev/upscaler/venv/bin/python
```

プロジェクトディレクトリ内の`venv`配下のPythonが表示されれば成功です。

### 4. pipのアップグレード（推奨）

最新版のpipを使用するため、アップグレードします：

```bash
pip install --upgrade pip
```

---

## 依存関係のインストール

### 1. PyTorchのインストール

#### macOS (M1/M2) の場合

```bash
pip install torch torchvision torchaudio
```

#### macOS (Intel) / Linux の場合

```bash
pip install torch torchvision torchaudio
```

#### Windows / CUDA対応GPU の場合

```bash
# CUDA 11.8の場合
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1の場合
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**インストール確認:**
```bash
python -c "import torch; print(torch.__version__)"
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"  # macOS M1/M2の場合
```

### 2. 画像処理ライブラリのインストール

```bash
pip install opencv-python pillow numpy
```

### 3. Real-ESRGAN関連のインストール

```bash
pip install realesrgan basicsr gfpgan
```

**注意:** 初回インストール時、モデルファイルが自動的にダウンロードされます。

### 4. Stable Diffusion関連のインストール（ai_upscaler2.pyを使用する場合）

```bash
pip install diffusers transformers accelerate
```

**追加の依存関係（必要に応じて）:**
```bash
pip install safetensors xformers  # メモリ効率化（オプション）
```

### 5. その他の依存関係

```bash
pip install tqdm  # プログレスバー表示用
```

### 6. 一括インストール（推奨）

すべての依存関係を一度にインストールする場合：

```bash
pip install torch torchvision torchaudio opencv-python pillow numpy realesrgan basicsr gfpgan diffusers transformers accelerate tqdm
```

---

## 動作確認

### 1. Pythonパッケージのインポート確認

以下のコマンドで、主要なパッケージが正しくインストールされているか確認します：

```bash
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import PIL; print('Pillow:', PIL.__version__)"
python -c "from realesrgan import RealESRGANer; print('Real-ESRGAN: OK')"
python -c "from diffusers import StableDiffusionControlNetImg2ImgPipeline; print('Diffusers: OK')"
```

すべてのコマンドがエラーなく実行されれば、インストールは成功です。

### 2. ディレクトリ構造の確認

プロジェクトディレクトリに以下のディレクトリが存在することを確認します：

```bash
ls -la
# または
dir  # Windowsの場合
```

**確認項目:**
- `images/` - 入力画像ディレクトリ（存在しない場合は作成）
- `venv/` - 仮想環境ディレクトリ
- `ai_upscaler.py` - スクリプトファイル
- `ai_upscaler2.py` - スクリプトファイル

### 3. 入力画像ディレクトリの作成

`images`ディレクトリが存在しない場合は作成します：

```bash
mkdir -p images
# または
mkdir images  # Windowsの場合
```

---

## 実行方法

### 仮想環境の有効化（毎回必要）

実行前に、必ず仮想環境を有効化します：

```bash
# macOS/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### ai_upscaler.py の実行

#### 基本的な実行

```bash
python ai_upscaler.py
```

#### オプション付きの実行例

```bash
# 自動モードで実行
python ai_upscaler.py --mode auto

# 常にGFPGANを適用
python ai_upscaler.py --mode always

# CPUで実行
python ai_upscaler.py --device cpu

# カスタムディレクトリを指定
python ai_upscaler.py --input-dir ./my_images --output-dir ./my_output
```

### ai_upscaler2.py の実行

#### 基本的な実行

```bash
python ai_upscaler2.py
```

**初回実行時の注意:**
- Stable Diffusionモデル（約4GB）が自動ダウンロードされます
- ControlNet Tileモデル（約1.4GB）が自動ダウンロードされます
- インターネット接続が必要です
- ダウンロードには時間がかかります（数分〜数十分）

#### オプション付きの実行例

```bash
# Denoising Strengthを調整
python ai_upscaler2.py --denoising-strength 0.15

# CPUで実行
python ai_upscaler2.py --device cpu

# カスタムモデルを使用
python ai_upscaler2.py --model-id "custom-model-id"
```

### 実行結果の確認

処理が完了すると、以下のディレクトリに結果が保存されます：

- `ai_upscaler.py` → `output/` ディレクトリ
- `ai_upscaler2.py` → `output2/` ディレクトリ

```bash
ls output/
# または
ls output2/
```

---

## トラブルシューティング

### 仮想環境の問題

#### 問題: `venv`コマンドが見つからない

**解決方法:**
```bash
python3 -m venv venv
```

#### 問題: 仮想環境を有効化できない

**解決方法:**
- パスを確認してください
- プロジェクトディレクトリにいることを確認してください
- 実行権限を確認してください（macOS/Linux）:
  ```bash
  chmod +x venv/bin/activate
  ```

### インストールの問題

#### 問題: `pip install`でエラーが発生する

**解決方法:**
1. pipをアップグレード:
   ```bash
   pip install --upgrade pip
   ```

2. 仮想環境が有効化されているか確認

3. インターネット接続を確認

4. プロキシ設定が必要な場合:
   ```bash
   pip install --proxy http://proxy.example.com:8080 [パッケージ名]
   ```

#### 問題: PyTorchのインストールに失敗する

**解決方法:**
1. 公式サイトから適切なバージョンを確認:
   - [PyTorch公式サイト](https://pytorch.org/get-started/locally/)

2. システムに応じたコマンドを使用:
   ```bash
   # macOS M1/M2
   pip install torch torchvision torchaudio
   
   # CPUのみ
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   ```

#### 問題: Real-ESRGANのインストールに失敗する

**解決方法:**
```bash
# 個別にインストール
pip install basicsr
pip install realesrgan
pip install gfpgan
```

### 実行時の問題

#### 問題: `ModuleNotFoundError`が発生する

**解決方法:**
1. 仮想環境が有効化されているか確認
2. 必要なパッケージがインストールされているか確認:
   ```bash
   pip list
   ```
3. 不足しているパッケージをインストール

#### 問題: メモリ不足エラー

**解決方法:**
1. CPUで実行:
   ```bash
   python ai_upscaler2.py --device cpu
   ```

2. 画像サイズを小さくする

3. バッチ処理を避け、1枚ずつ処理

#### 問題: Mac M1でMPSが使用できない

**解決方法:**
1. PyTorchのバージョンを確認:
   ```bash
   python -c "import torch; print(torch.backends.mps.is_available())"
   ```

2. `False`が返る場合、CPUで実行:
   ```bash
   python ai_upscaler2.py --device cpu
   ```

#### 問題: モデルのダウンロードに失敗する

**解決方法:**
1. インターネット接続を確認

2. Hugging Faceのアクセストークンが必要な場合:
   ```bash
   pip install huggingface_hub
   huggingface-cli login
   ```

3. プロキシ設定を確認

4. 手動でモデルをダウンロード:
   - [Hugging Face Model Hub](https://huggingface.co/models)

### その他の問題

#### 問題: SSL証明書エラー（macOS）

**解決方法:**
コード内でSSL証明書の検証を無効化していますが、問題が続く場合:

```bash
# 証明書をインストール
/Applications/Python\ 3.10/Install\ Certificates.command
```

#### 問題: 画像が読み込めない

**解決方法:**
1. 画像ファイルのパスを確認
2. 画像形式が対応しているか確認（jpg, png, webp）
3. ファイルの権限を確認

---

## 仮想環境の無効化

作業が終わったら、仮想環境を無効化できます：

```bash
deactivate
```

プロンプトの先頭から`(venv)`が消えれば成功です。

---

## 仮想環境の削除

仮想環境を削除する場合：

```bash
# 仮想環境を無効化
deactivate

# 仮想環境ディレクトリを削除
rm -rf venv  # macOS/Linux
# または
rmdir /s venv  # Windows
```

---

## 次のステップ

環境設定が完了したら、[README.md](README.md)を参照して、各スクリプトの詳細な使用方法を確認してください。

---

## 参考リンク

- [Python venv 公式ドキュメント](https://docs.python.org/3/library/venv.html)
- [PyTorch インストールガイド](https://pytorch.org/get-started/locally/)
- [Real-ESRGAN GitHub](https://github.com/xinntao/Real-ESRGAN)
- [Diffusers ドキュメント](https://huggingface.co/docs/diffusers)

