# ピクセルアート高精細化実装計画

## 要望
`pixelArt_upscaler.py`の動作結果は良好だが、高精細感が低いため、以下の改善を検討：

1. **ハイブリッド・アップスケーリング**
   - xBRZ: 形状をベクター化（ジャギー除去）
   - Real-CUGAN (Mac/MPS対応): ぼやけた境界線を「高周波」で再描画し、線を引き締める
   - Unsharp Mask: マイクロコントラストを強調し、精細感を出す

2. **Real-CUGAN (Proモデル)**
   - ドット絵特有の「色の境界」を非常に強く意識して学習されている
   - upscale=2 や 4 で回すと、xBRZでボケた部分が「描き込み」に近いレベルまで鋭くなる

## 調査結果

### 1. Real-CUGANについて
- **概要**: アニメ・イラスト向けの超解像モデル
- **特徴**: 
  - ドット絵特有の「色の境界」を強く意識して学習
  - 高周波成分を再描画し、線を引き締める
  - Proモデルが特に高品質
- **実装方法**: 
  - GitHubリポジトリからコードとモデルを取得
  - PyTorchベースで実装
  - Mac/MPS対応の確認が必要

### 2. Unsharp Maskについて
- **既存実装**: `ai_upscaler4.py`で実装済み
- **実装方法**: OpenCVの`GaussianBlur`と`addWeighted`を使用
- **パラメータ調整**: マイクロコントラスト強調のため、パラメータを調整

### 3. xBRZについて
- **現状**: 簡易実装（Nearest neighbor + バイラテラルフィルタ）
- **改善**: より本格的なxBRZアルゴリズムの実装を検討

## 実装計画

### フェーズ1: Real-CUGANの調査と統合

#### 1.1 Real-CUGANのリポジトリ確認
- GitHubリポジトリを確認
- モデルファイルのダウンロード方法を確認
- Mac/MPS対応の確認

#### 1.2 Real-CUGANの実装
- モデルの初期化処理
- 推論処理の実装
- Mac/MPS対応の確認と修正

#### 1.3 Proモデルの統合
- Proモデルのダウンロード
- Proモデルの読み込み処理
- upscale=2, 4の対応

### フェーズ2: ハイブリッド・アップスケーリングの実装

#### 2.1 xBRZの改善
- より本格的なxBRZアルゴリズムの実装
- または、既存の簡易実装を改善（パラメータ調整）

#### 2.2 パイプラインの構築
```
入力画像
  ↓
xBRZ（形状のベクター化、ジャギー除去）
  ↓
Real-CUGAN（高周波再描画、線の引き締め）
  ↓
Unsharp Mask（マイクロコントラスト強調）
  ↓
出力画像
```

#### 2.3 パラメータ調整
- 各ステップのパラメータを調整
- 品質と処理速度のバランスを最適化

### フェーズ3: Real-CUGAN (Proモデル) の直接適用

#### 3.1 Proモデルの実装
- Proモデルの初期化
- upscale=2, 4の対応
- 色の境界を強調する処理

#### 3.2 使用方法の追加
- `--method cugan-pro`オプションの追加
- `--cugan-scale`オプションの追加（2, 4）

### フェーズ4: 統合と最適化

#### 4.1 既存コードとの統合
- `pixelArt_upscaler.py`に統合
- 既存の手法との共存

#### 4.2 パラメータ調整
- 各手法のパラメータを調整
- 品質と処理速度のバランスを最適化

#### 4.3 テストと評価
- 各手法の結果を比較
- 品質と処理速度を評価

## 実装詳細

### クラス構造の拡張

```python
class PixelArtUpscaler:
    def __init__(self, device='mps', method='hybrid', scale=4, cugan_model='pro'):
        """
        Args:
            device: 使用デバイス ('mps', 'cuda', 'cpu')
            method: アップスケール手法
                - 'hybrid': ハイブリッド（xBRZ + Real-CUGAN + Unsharp Mask）
                - 'cugan-pro': Real-CUGAN Proモデルの直接適用
                - 'xbrz': xBRZのみ
                - 'hqnx': HQnXのみ
                - 'srmd': SRMD
                - 'swinir': SwinIR-M
            scale: スケール倍率 (2, 3, 4, 6)
            cugan_model: Real-CUGANモデルタイプ ('pro', 'standard')
        """
    
    def _init_cugan(self, model_type='pro'):
        """Real-CUGANモデルの初期化"""
    
    def _upscale_hybrid(self, img):
        """ハイブリッド・アップスケーリング"""
        # 1. xBRZで形状をベクター化
        xbrz_result = self._upscale_xbrz_improved(img)
        
        # 2. Real-CUGANで高周波再描画
        cugan_result = self._upscale_cugan(xbrz_result)
        
        # 3. Unsharp Maskでマイクロコントラスト強調
        final_result = self._apply_unsharp_mask(cugan_result)
        
        return final_result
    
    def _upscale_cugan_pro(self, img, scale=4):
        """Real-CUGAN Proモデルで直接アップスケール"""
    
    def _upscale_xbrz_improved(self, img):
        """改善されたxBRZアルゴリズム"""
    
    def _apply_unsharp_mask(self, img, radius=1.0, amount=1.5):
        """Unsharp Maskでマイクロコントラスト強調"""
```

### コマンドライン引数の拡張

```python
parser.add_argument(
    '--method',
    type=str,
    default='hybrid',
    choices=['hybrid', 'cugan-pro', 'xbrz', 'hqnx', 'srmd', 'swinir'],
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
    help='Real-CUGANのスケール倍率 (デフォルト: 4)'
)
```

## リスクと対策

### リスク1: Real-CUGANの実装が複雑
- **対策**: 
  - 既存のリポジトリを参考に実装
  - 段階的に実装（まずは基本実装、その後Proモデル）

### リスク2: Mac/MPS対応が不完全
- **対策**: 
  - MPSが使用できない場合はCPUにフォールバック
  - 必要に応じてCUDA対応も検討

### リスク3: 処理時間の増加
- **対策**: 
  - 各ステップの処理時間を測定
  - 必要に応じて並列処理を検討

### リスク4: メモリ使用量の増加
- **対策**: 
  - 画像サイズに応じて処理を分割
  - メモリ効率の良い実装を検討

## 実装順序（推奨）

1. **Step 1**: Real-CUGANの調査と基本実装
   - リポジトリの確認
   - 基本モデルの実装
   - Mac/MPS対応の確認

2. **Step 2**: Unsharp Maskの改善
   - 既存実装の確認
   - マイクロコントラスト強調のパラメータ調整

3. **Step 3**: xBRZの改善
   - より本格的なアルゴリズムの実装
   - または、既存実装のパラメータ調整

4. **Step 4**: ハイブリッド・アップスケーリングの実装
   - パイプラインの構築
   - パラメータ調整

5. **Step 5**: Real-CUGAN Proモデルの統合
   - Proモデルの実装
   - 直接適用オプションの追加

6. **Step 6**: 統合テストと最適化
   - 各手法の結果を比較
   - 品質と処理速度を評価

## 次のステップ

1. Real-CUGANのGitHubリポジトリを確認
2. 実装方法を調査
3. ユーザーに計画を提示
4. 許可を得た後、Step 1から実装開始

