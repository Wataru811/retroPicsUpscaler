# トランスフォーマーベース超解像実装プラン

## 背景

現在の`ai_upscaler2.py`（Real-ESRGAN + Stable Diffusion ControlNet Tile）では、AI独特の癖のある画像が生成され、品質改善が確認できない問題があります。

次のチャレンジとして、Real-ESRGANよりも新しい**トランスフォーマーベースの手法**（SwinIRやHAT）を使用する実装プランを策定します。

---

## 1. 手法の概要

### 1.1 SwinIR (Swin Transformer for Image Restoration)

**特徴:**
- Swin Transformerアーキテクチャを基盤とした画像復元モデル
- ウィンドウベースの自己アテンション機構を使用
- 高品質な超解像とノイズ除去を実現
- Real-ESRGANよりも自然な結果が期待できる

**論文:** [SwinIR: Image Restoration Using Swin Transformer](https://arxiv.org/abs/2103.14030)

**モデルタイプ:**
- Classical SR: 古典的な超解像（クリーンな画像向け）
- Real-world SR: 実世界の画像向け（ノイズやアーティファクト除去）
- Lightweight SR: 軽量版（メモリ効率重視）

### 1.2 HAT (Hybrid Attention Transformer)

**特徴:**
- チャネルアテンションとウィンドウベースの自己アテンションを組み合わせたハイブリッドアテンション機構
- SwinIRを改良した最新手法
- より高いPSNR/SSIM値と視覚的に優れた結果
- チャネルアテンションにより、より細かい特徴を捉える

**論文:** [Activating More Pixels in Image Super-Resolution Transformer](https://arxiv.org/abs/2205.04437)

**モデルタイプ:**
- Classical SR: 古典的な超解像
- Real-world SR: 実世界の画像向け

---

## 2. 実装方針

### 2.1 既存パッケージの活用

**basicsrパッケージ:**
- 既に`venv`にインストール済み
- SwinIRのアーキテクチャ実装が含まれている（`basicsr/archs/swinir_arch.py`）
- モデル読み込みと推論のためのユーティリティが利用可能

**実装アプローチ:**
1. basicsrのSwinIR実装を活用
2. 学習済みモデルをダウンロード
3. 既存の`ai_upscaler.py`の構造を参考に実装
4. Mac M1（MPS）対応

### 2.2 モデルの選択

**推奨モデル:**

#### SwinIR
- **Real-world SR (Large)**: `003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth`
  - 実世界の画像向け
  - 4倍アップスケール
  - 高品質だがメモリ使用量が多い

- **Real-world SR (Medium)**: `003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-M_x4_GAN.pth`
  - メモリ効率を重視
  - 品質と速度のバランス

#### HAT
- **Real-world SR**: `HAT_SRx4_ImageNet-pretrain.pth`
  - SwinIRを改良した最新モデル
  - より高品質な結果が期待できる

---

## 3. 実装ステップ

### ステップ1: 環境確認と準備

```bash
# basicsrがインストールされているか確認
python -c "from basicsr.archs.swinir_arch import SwinIR; print('SwinIR available')"

# 必要な追加パッケージ
pip install timm  # SwinIRで使用される可能性がある
```

### ステップ2: モデルダウンロードスクリプトの作成

**モデルダウンロード先:**
- SwinIR: https://github.com/JingyunLiang/SwinIR/releases
- HAT: https://github.com/XPixelGroup/HAT/releases

**ダウンロードスクリプト例:**
```python
# download_models.py
import os
import urllib.request

models = {
    'swinir_real_sr_large': {
        'url': 'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth',
        'path': 'models/swinir_real_sr_large_x4.pth'
    },
    'swinir_real_sr_medium': {
        'url': 'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-M_x4_GAN.pth',
        'path': 'models/swinir_real_sr_medium_x4.pth'
    }
}

def download_model(name, url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        print(f"Downloading {name}...")
        urllib.request.urlretrieve(url, path)
        print(f"Downloaded to {path}")
    else:
        print(f"{name} already exists at {path}")
```

### ステップ3: ai_upscaler3.py の実装

**基本構造:**
```python
class AIUpscaleEngine3:
    def __init__(self, device='mps', model_type='swinir_real_sr_large'):
        """
        Args:
            device: 使用デバイス ('mps', 'cuda', 'cpu')
            model_type: モデルタイプ ('swinir_real_sr_large', 'swinir_real_sr_medium', 'hat')
        """
        self.device = device
        self.model_type = model_type
        self.model = self._init_model()
    
    def _init_model(self):
        """SwinIRまたはHATモデルの初期化"""
        # basicsrのSwinIRアーキテクチャを使用
        # 学習済み重みを読み込み
        pass
    
    def upscale(self, img):
        """画像を4倍アップスケール"""
        # モデル推論
        pass
```

**実装のポイント:**
1. **画像の前処理:**
   - 8の倍数にパディング（SwinIRの要件）
   - RGB形式への変換
   - 正規化（0-1範囲）

2. **推論処理:**
   - タイル処理（大画像の場合）
   - バッチ処理の最適化

3. **後処理:**
   - パディングの除去
   - 出力形式の変換

### ステップ4: Mac M1対応

**MPSデバイスの使用:**
```python
import torch

if device == 'mps':
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
```

**メモリ最適化:**
- タイル処理の実装
- 勾配計算の無効化（`torch.no_grad()`）
- モデルの評価モード（`model.eval()`）

---

## 4. 実装詳細

### 4.1 SwinIR実装の詳細

**モデルアーキテクチャ:**
```python
from basicsr.archs.swinir_arch import SwinIR
import torch

# Real-world SR用の設定
model = SwinIR(
    upscale=4,
    in_chans=3,
    img_size=64,
    window_size=8,
    img_range=1.0,
    depths=[6, 6, 6, 6, 6, 6, 6, 6, 6],
    embed_dim=180,
    num_heads=[6, 6, 6, 6, 6, 6, 6, 6, 6],
    mlp_ratio=2,
    upsampler='nearest+conv',
    resi_connection='1conv'
)
```

**推論処理:**
```python
def upscale_image(model, img, device):
    # 前処理
    img_tensor = preprocess_image(img)
    img_tensor = img_tensor.to(device)
    
    # 推論
    with torch.no_grad():
        model.eval()
        output = model(img_tensor)
    
    # 後処理
    output_img = postprocess_image(output)
    return output_img
```

### 4.2 HAT実装の詳細

**HATの実装:**
- HATはbasicsrに含まれていない可能性がある
- 別途リポジトリから取得する必要がある
- または、SwinIRをベースにカスタム実装

**代替案:**
- SwinIRを優先的に実装
- HATは後続の改善として検討

---

## 5. 実装計画

### Phase 1: SwinIR実装（優先）

**目標:** SwinIRを使用した基本的なアップスケーラーを実装

**タスク:**
1. ✅ モデルダウンロードスクリプトの作成
2. ✅ `ai_upscaler3.py`の基本構造作成
3. ✅ SwinIRモデルの読み込み実装
4. ✅ 推論処理の実装
5. ✅ Mac M1対応
6. ✅ テストと動作確認

**期間:** 1-2日

### Phase 2: 最適化と改善

**目標:** パフォーマンスと品質の向上

**タスク:**
1. タイル処理の実装（大画像対応）
2. メモリ使用量の最適化
3. 処理速度の改善
4. 複数モデルの選択機能

**期間:** 1日

### Phase 3: HAT実装（オプション）

**目標:** HATモデルの実装

**タスク:**
1. HATリポジトリの調査
2. HATモデルの実装
3. SwinIRとの比較

**期間:** 1-2日

---

## 6. 期待される効果

### 6.1 品質面

- **より自然な結果:** トランスフォーマーベースの手法により、AI独特の癖が少ない
- **細部の保持:** アテンション機構により、細かい特徴をより正確に保持
- **アーティファクトの削減:** Real-ESRGANよりも少ないアーティファクト

### 6.2 技術面

- **最新技術の活用:** 2021-2022年の最新手法
- **拡張性:** 他のトランスフォーマーベース手法への移行が容易
- **研究ベース:** 学術的に検証された手法

---

## 7. リスクと対策

### 7.1 リスク

1. **メモリ使用量:** SwinIR-Largeはメモリを多く使用
   - **対策:** Mediumモデルを使用、タイル処理の実装

2. **処理速度:** Real-ESRGANより遅い可能性
   - **対策:** 最適化、バッチ処理の改善

3. **モデルの互換性:** basicsrのバージョン依存
   - **対策:** バージョン固定、テスト

### 7.2 フォールバック

- SwinIRが失敗した場合、Real-ESRGANにフォールバック
- モデル選択機能の実装

---

## 8. 次のアクション

### 即座に実行可能

1. **モデルダウンロードスクリプトの作成**
2. **`ai_upscaler3.py`の基本実装**
3. **SwinIR Real-world SR (Medium)の実装**（メモリ効率重視）

### 検討事項

1. HATの実装優先度
2. 既存の`ai_upscaler2.py`との統合方法
3. ユーザーインターフェースの改善

---

## 9. 参考リソース

### 公式リポジトリ

- **SwinIR:** https://github.com/JingyunLiang/SwinIR
- **HAT:** https://github.com/XPixelGroup/HAT
- **BasicSR:** https://github.com/XPixelGroup/BasicSR

### 論文

- SwinIR: https://arxiv.org/abs/2103.14030
- HAT: https://arxiv.org/abs/2205.04437

### モデルダウンロード

- SwinIR: https://github.com/JingyunLiang/SwinIR/releases
- HAT: https://github.com/XPixelGroup/HAT/releases

---

## 10. 実装開始の準備

このプランに基づいて、以下の順序で実装を開始します：

1. **モデルダウンロード機能の実装**
2. **`ai_upscaler3.py`の基本実装**
3. **SwinIR Real-world SR (Medium)の統合**
4. **テストと動作確認**

実装を開始する準備ができましたら、お知らせください。

