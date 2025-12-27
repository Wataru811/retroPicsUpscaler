# ピクセルアート用アップスケーラー実装計画

## 要望
- ファイル名: `pixelArt_upscaler.py`
- 使用アルゴリズム: xBRZ / HQnX、SRMD / SwinIR-M
- 出力先: `output_pixelArt` ディレクトリ

## 調査結果

### 1. 既存コードの確認
- `ai_upscaler3.py`: SwinIR-Mの実装方法を確認済み
- `ai_upscaler4.py`: SwinIR-Mの実装方法を確認済み
- SwinIR-Mモデル: `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth` を使用可能

### 2. 各アルゴリズムの実装方法

#### xBRZ / HQnX
- **現状**: Python用の標準ライブラリは見つからない
- **実装方針**:
  - **案1（推奨）**: OpenCVまたはPillowで実装
    - xBRZ: OpenCVの`cv2.resize()`にカスタム補間アルゴリズムを実装
    - HQnX: Pillowの`Image.resize()`にカスタムフィルタを実装
  - **案2**: C++実装をPythonから呼び出す（`xbrzscale`コマンドラインツールを使用）
  - **案3**: 既存のPython実装を探す（`pixelart-upscaler`などのライブラリ）

#### SRMD
- **現状**: BasicSRに含まれている可能性があるが、確認が必要
- **実装方針**:
  - BasicSRのSRMD実装を確認
  - 見つからない場合は、SwinIR-Mのみを使用

#### SwinIR-M
- **現状**: 既存コードで実装済み
- **実装方針**: `ai_upscaler3.py`の実装を参考に統合

## 実装計画

### フェーズ1: 基本構造の作成
1. `pixelArt_upscaler.py`の基本構造を作成
   - 既存の`ai_upscaler3.py`を参考にクラス構造を設計
   - コマンドライン引数の解析（`argparse`）
   - 入力画像の読み込み処理
   - 出力ディレクトリ（`output_pixelArt`）の作成

### フェーズ2: SwinIR-Mの統合
1. 既存のSwinIR-M実装を統合
   - `ai_upscaler3.py`の`_init_model()`と`upscale()`を参考
   - モデルダウンロード処理を統合
   - 前処理・後処理を統合

### フェーズ3: SRMDの実装
1. BasicSRでSRMDが利用可能か確認
2. 利用可能な場合:
   - SRMDモデルの初期化処理を実装
   - アップスケール処理を実装
3. 利用不可能な場合:
   - SRMDはスキップし、SwinIR-Mのみを使用

### フェーズ4: xBRZ / HQnXの実装
1. **優先順位1**: OpenCV/Pillowで実装
   - xBRZアルゴリズムをPythonで実装
   - HQnXアルゴリズムをPythonで実装
2. **優先順位2**: 既存ライブラリを探す
   - `pixelart-upscaler`などのライブラリを調査
3. **優先順位3**: C++実装を呼び出す
   - `xbrzscale`コマンドラインツールを使用（subprocess経由）

### フェーズ5: 統合とテスト
1. 各アルゴリズムを選択可能にする
   - `--method`オプションで選択（`xbrz`, `hqnx`, `srmd`, `swinir`）
2. バッチ処理対応
   - `images/`ディレクトリ内の全画像を処理
3. 出力ファイル名の命名規則
   - `{method}_{元のファイル名}`（例: `xbrz_1.jpg`, `swinir_1.jpg`）

## 実装詳細

### クラス構造
```python
class PixelArtUpscaler:
    def __init__(self, device='mps', method='swinir'):
        """
        Args:
            device: 使用デバイス ('mps', 'cuda', 'cpu')
            method: アップスケール手法 ('xbrz', 'hqnx', 'srmd', 'swinir')
        """
    
    def _init_xbrz(self):
        """xBRZアルゴリズムの初期化"""
    
    def _init_hqnx(self):
        """HQnXアルゴリズムの初期化"""
    
    def _init_srmd(self):
        """SRMDモデルの初期化"""
    
    def _init_swinir(self):
        """SwinIR-Mモデルの初期化"""
    
    def upscale_xbrz(self, img, scale=4):
        """xBRZでアップスケール"""
    
    def upscale_hqnx(self, img, scale=4):
        """HQnXでアップスケール"""
    
    def upscale_srmd(self, img, scale=4):
        """SRMDでアップスケール"""
    
    def upscale_swinir(self, img, scale=4):
        """SwinIR-Mでアップスケール"""
    
    def run_pipeline(self, input_path, output_path=None):
        """パイプライン実行"""
```

### コマンドライン引数
- `--method`: 使用手法（`xbrz`, `hqnx`, `srmd`, `swinir`、デフォルト: `swinir`）
- `--scale`: スケール倍率（2, 3, 4など、デフォルト: 4）
- `--device`: 使用デバイス（`mps`, `cuda`, `cpu`、デフォルト: `mps`）
- `--input-dir`: 入力画像ディレクトリ（デフォルト: `images`）
- `--output-dir`: 出力画像ディレクトリ（デフォルト: `output_pixelArt`）

## リスクと対策

### リスク1: xBRZ/HQnXのPython実装が複雑
- **対策**: まずは既存ライブラリを探し、見つからない場合はOpenCV/Pillowで簡易実装

### リスク2: SRMDがBasicSRに含まれていない
- **対策**: SRMDはスキップし、SwinIR-Mのみを使用

### リスク3: ピクセルアート特有の処理が必要
- **対策**: 必要に応じて、前処理（色数削減など）や後処理（エッジ強調など）を追加

## 実装順序（推奨）

1. **Step 1**: 基本構造とSwinIR-Mの統合（既存コードを参考に実装可能）
2. **Step 2**: SRMDの確認と実装（可能な場合）
3. **Step 3**: xBRZ/HQnXの実装（調査と実装）
4. **Step 4**: 統合テストと最適化

## 次のステップ

1. ユーザーに計画を提示
2. 許可を得た後、Step 1から実装開始
3. 各ステップで動作確認とユーザーフィードバック

