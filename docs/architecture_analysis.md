# SAM3 Tracking Zoo - プロジェクトアーキテクチャ詳細分析

**作成日:** 2025-12-29
**バージョン:** 1.0

---

## 目次

1. [プロジェクト概要](#1-プロジェクト概要)
2. [全体アーキテクチャ](#2-全体アーキテクチャ)
3. [コアモジュール](#3-コアモジュール)
4. [モデルアーキテクチャ](#4-モデルアーキテクチャ)
5. [データ入出力関係](#5-データ入出力関係)
6. [処理の流れ](#6-処理の流れ)
7. [トラッカー別の特徴](#7-トラッカー別の特徴)
8. [依存関係とライブラリ](#8-依存関係とライブラリ)
9. [評価とベンチマーク](#9-評価とベンチマーク)

---

## 1. プロジェクト概要

### 1.1 プロジェクトの目的

SAM3 Tracking Zooは、SAM2時代に開発された複数のトラッキング手法をSAM3バックボーンに統合し、統一されたベンチマークと公平な評価環境を提供するリサーチプロジェクトです。

### 1.2 主な特徴

- **統一実装**: 6つのトラッキング手法の一貫した実装
- **標準化された推論**: 共通のインターフェースによる公平な比較
- **包括的な評価**: 10以上のベンチマークデータセットに対応
- **モジュラーアーキテクチャ**: 明確な責任分離（検出器、トラッカー、メモリ）

### 1.3 含まれるトラッカー

| トラッカー | オリジナル論文 | 説明 |
|-----------|--------------|------|
| **baseline** | [SAM3](https://arxiv.org/abs/2511.16719) | SAM3標準トラッカー |
| **DAM4SAM-3** | [DAM4SAM](https://ieeexplore.ieee.org/document/11094917) | 動的関係モデリング（DRM）を追加 |
| **SAMURAI-3** | [SAMURAI](https://arxiv.org/abs/2411.11922) | 時間的推論の強化 |
| **HiM2SAM-3** | [HiM2SAM](https://arxiv.org/abs/2507.07603) | 階層的マッチングとポイントトラッキング |
| **SAMITE-3** | [SAMITE](https://arxiv.org/abs/2507.21732) | 時間的エンコーディングとフレーム選択 |
| **SAM3Long** | [SAM2Long](https://openaccess.thecvf.com/content/ICCV2025/html/Ding_SAM2Long_Enhancing_SAM_2_for_Long_Video_Segmentation_with_a_ICCV_2025_paper.html) | 長時間ビデオセグメンテーション |

---

## 2. 全体アーキテクチャ

### 2.1 ディレクトリ構造

```
SAM3_Tracking_Zoo/
├── baseline/                    # SAM3標準トラッカー
│   ├── sam3/                   # SAM3モデル実装
│   │   ├── model/             # モデルアーキテクチャ
│   │   ├── train/             # トレーニング関連
│   │   ├── eval/              # 評価ツール
│   │   └── model_builder.py  # モデル構築
│   ├── utils/                  # ユーティリティ
│   │   ├── dataset_utils.py  # データセットローダー
│   │   ├── utils.py          # 汎用ユーティリティ
│   │   └── vot_utils.py      # VOT統合
│   ├── tracker.py             # トラッカーラッパー
│   ├── config.yaml            # 設定ファイル
│   ├── run_lasot.py           # LaSOT実行スクリプト
│   ├── run_tnl2k.py           # TNL2K実行スクリプト
│   ├── run_got10k.py          # GOT-10k実行スクリプト
│   ├── run_trackingnet.py     # TrackingNet実行スクリプト
│   ├── run_didi.py            # DiDi実行スクリプト
│   ├── run_latot.py           # LaToT実行スクリプト
│   ├── vot20.py / vot22.py / vot24.py  # VOTベンチマーク
│   └── didi-workspace/        # DiDi固有の設定
├── DAM4SAM-3/                  # DAM4SAM適応版（同様の構造）
├── SAMURAI-3/                  # SAMURAI適応版（同様の構造）
├── HiM2SAM-3/                  # HiM2SAM適応版（同様の構造）
├── SAMITE-3/                   # SAMITE適応版（同様の構造）
├── SAM3Long/                   # SAM2Long適応版（同様の構造）
├── assets/                     # 画像とリソース
├── docs/                       # ドキュメント
└── README.md                   # メインドキュメント
```

### 2.2 アーキテクチャ図

```
┌─────────────────────────────────────────────────────────────┐
│                  SAM3 Video Model                           │
│  (Sam3VideoInferenceWithInstanceInteractivity)              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────────────────┐  ┌─────────────────────────┐│
│  │   Detector               │  │   Tracker               ││
│  │ (Sam3ImageOnVideoMultiGPU)│  │ (Sam3TrackerPredictor)  ││
│  ├──────────────────────────┤  ├─────────────────────────┤│
│  │ - Backbone (VL融合)      │  │ - Memory管理            ││
│  │ - Transformer            │  │ - 時間的モデリング       ││
│  │ - Segmentation Head      │  │ - マルチオブジェクト    ││
│  │ - Geometry Encoder       │  │ - インタラクション処理  ││
│  └──────────────────────────┘  └─────────────────────────┘│
│                                                             │
│  共有コンポーネント:                                         │
│  - SAM3VLBackbone (Visual + Text Encoder)                   │
│  - Memory Encoder & Fuser                                   │
│  - Feature Cache & Output Dict                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. コアモジュール

### 3.1 SAM3モデルコア（`sam3/`ディレクトリ）

#### 3.1.1 モデルビルダー（`model_builder.py`）

**主要関数:**
- `build_sam3_video_model()`: 完全なSAM3ビデオトラッキングモデルを構築
- `build_sam3_image_model()`: SAM3画像セグメンテーションモデルを構築
- `build_tracker()`: トラッカーモジュール専用の構築

**構築プロセス:**
1. Vision Transformer (ViT)バックボーンの作成
2. テキストエンコーダーの初期化
3. Visual-Languageコンバイナーの統合
4. Transformerエンコーダー/デコーダーの設定
5. メモリシステムの構築
6. チェックポイントの読み込み

### 3.2 ビジョンバックボーン（`sam3/model/vitdet.py`）

**ViTアーキテクチャ:**
- **入力サイズ**: 1008×1008（SAM2の1024×1024から変更）
- **パッチサイズ**: 14×14
- **埋め込み次元**: 1024
- **深さ**: 32層
- **ヘッド数**: 16
- **MLPレシオ**: 4.625
- **特徴**:
  - RoPE（回転位置埋め込み）
  - ウィンドウアテンション（サイズ24）
  - グローバルアテンション（層7, 15, 23, 31）
  - 絶対位置埋め込み（タイル対応）

**コード例:**
```python
ViT(
    img_size=1008,
    patch_size=14,
    embed_dim=1024,
    depth=32,
    num_heads=16,
    mlp_ratio=4.625,
    global_att_blocks=(7, 15, 23, 31),
    use_rope=True,
    window_size=24,
)
```

### 3.3 テキストエンコーダー（`sam3/model/text_encoder_ve.py`）

**VETextEncoderアーキテクチャ:**
- **d_model**: 256
- **width**: 1024
- **ヘッド数**: 16
- **層数**: 24
- **機能**: テキストベースのプロンプティングを可能にする

**トークナイザー:**
- `SimpleTokenizer`（`sam3/model/tokenizer_ve.py`）
- BPEベースのトークン化
- 語彙サイズ: 49408

### 3.4 Visual-Languageコンバイナー（`sam3/model/vl_combiner.py`）

**SAM3VLBackbone:**
- Visual特徴とText特徴を融合
- マルチモーダルプロンプティングを実現
- スケーリングパラメータ（scalp）による調整

### 3.5 Transformerアーキテクチャ

#### 3.5.1 エンコーダー（`sam3/model/encoder.py`）

**TransformerEncoderFusion:**
- **層数**: 6
- **d_model**: 256
- **dim_feedforward**: 2048
- **ドロップアウト**: 0.1
- **機能**:
  - セルフアテンション
  - クロスアテンション（Visual ↔ Text）
  - 位置エンコーディング
  - アクティベーションチェックポイント

#### 3.5.2 デコーダー（`sam3/model/decoder.py`）

**TransformerDecoder:**
- **層数**: 6
- **クエリ数**: 200
- **特徴**:
  - DAC（Deformable Attention with Calibration）
  - ボックス改良
  - Presenceトークンサポート
  - マルチスケール特徴融合

### 3.6 メモリシステム（`sam3/model/memory.py`）

**コンポーネント:**

1. **SimpleMaskEncoder**: 前フレームのマスクをエンコード
   - CXBlock（Convolution + Self-Attention）使用
   - メモリ埋め込みを生成

2. **SimpleMaskDownSampler**: マスク解像度の削減
   - メモリ効率の向上
   - 64×64への縮小

3. **SimpleFuser**: メモリと現在の特徴を融合
   - クロスアテンション機構
   - 時間的情報の統合

**メモリ管理パラメータ:**
- `num_maskmem`: 7（最大メモリフレーム数）
- `memory_temporal_stride_for_eval`: 1
- メモリ選択戦略: 最新フレーム優先

### 3.7 トラッキングコンポーネント

#### 3.7.1 Sam3TrackerPredictor（`sam3/model/sam3_tracking_predictor.py`）

**主要機能:**
- フレームごとのトラッキング
- メモリ管理
- マルチオブジェクトサポート
- プロンプト処理（ポイント、ボックス、マスク）

**重要なメソッド:**
```python
@torch.inference_mode()
def init_state(
    self,
    video_height=None,
    video_width=None,
    num_frames=None,
    video_path=None,
):
    """推論状態の初期化"""

@torch.inference_mode()
def add_new_points_or_box(
    self,
    inference_state,
    frame_idx,
    obj_id,
    points=None,
    box=None,
):
    """新しいプロンプトの追加"""

@torch.inference_mode()
def propagate_in_video(
    self,
    inference_state,
    start_frame_idx=0,
):
    """ビデオ内での伝播"""
```

#### 3.7.2 Sam3TrackerBase（`sam3/model/sam3_tracker_base.py`）

**基本機能:**
- コアトラッキングロジック
- メモリアテンション機構
- Conditioning/Non-conditioningフレーム管理
- オブジェクトIDマッピング

### 3.8 セグメンテーションヘッド（`sam3/model/maskformer_segmentation.py`）

**UniversalSegmentationHead:**
- マルチスケールマスク予測
- 3段階のアップサンプリング
- ピクセルデコーダー統合

**PixelDecoder:**
- FPN（Feature Pyramid Network）スタイル
- 複数解像度の特徴マップ
- 高解像度出力の生成

### 3.9 ジオメトリエンコーダー（`sam3/model/geometry_encoders.py`）

**SequenceGeometryEncoder:**
- ボックス/ポイントプロンプトのエンコード
- 空間情報の位置エンコーディング
- 相対座標への変換サポート

---

## 4. モデルアーキテクチャ

### 4.1 SAM3ビデオモデルの構造

```
Sam3VideoInferenceWithInstanceInteractivity
│
├── Detector: Sam3ImageOnVideoMultiGPU
│   ├── Backbone: SAM3VLBackbone
│   │   ├── Visual: ViT + Sam3DualViTDetNeck
│   │   │   ├── 入力: 1008×1008
│   │   │   ├── 特徴スケール: [4.0, 2.0, 1.0, 0.5]
│   │   │   └── 出力: マルチスケール特徴マップ
│   │   └── Text: VETextEncoder
│   │       ├── トークナイザー: SimpleTokenizer
│   │       ├── 埋め込み: 1024次元
│   │       └── 出力: テキスト特徴
│   ├── Transformer
│   │   ├── Encoder: TransformerEncoderFusion (6層)
│   │   │   ├── セルフアテンション (8ヘッド)
│   │   │   └── クロスアテンション (8ヘッド)
│   │   └── Decoder: TransformerDecoder (6層)
│   │       ├── クエリ: 200
│   │       ├── DAC (Deformable Attention)
│   │       └── ボックス改良
│   ├── SegmentationHead: UniversalSegmentationHead
│   │   ├── PixelDecoder: 3段階アップサンプリング
│   │   └── マスク予測
│   └── GeometryEncoder: SequenceGeometryEncoder
│       └── プロンプトエンコーディング
│
└── Tracker: Sam3TrackerPredictor
    ├── Backbone: Detectorと共有
    ├── MaskMemBackbone: SimpleMaskEncoder
    │   ├── CXBlock (Conv + Attention)
    │   └── メモリ埋め込み生成
    ├── Memory System
    │   ├── MaskDownSampler: 64×64へ縮小
    │   ├── Fuser: メモリ融合
    │   └── Memory Bank: 最大7フレーム
    └── Inference State
        ├── Images: フレームバッファ
        ├── Output Dict: トラッキング結果
        │   ├── cond_frame_outputs
        │   └── non_cond_frame_outputs
        └── Object Management
            ├── obj_id_to_idx
            └── point/mask inputs
```

### 4.2 主要パラメータ

| パラメータ | 値 | 説明 |
|-----------|---|------|
| **入力画像サイズ** | 1008×1008 | SAM2の1024から変更 |
| **正規化** | ImageNet統計 | mean=[0.485,0.456,0.406]<br>std=[0.229,0.224,0.225] |
| **メモリフレーム数** | 7 | `num_maskmem=7` |
| **Hotstartディレイ** | 15フレーム | 安定性のための遅延 |
| **時間的曖昧性除去** | 設定可能 | `apply_temporal_disambiguation` |
| **最大ポイント数** | 16 | プロンプトエンコーダー内 |
| **非重複マスク** | True | 出力時のマスク処理 |

### 4.3 入力プロンプトの種類

1. **ポイントプロンプト**
   - 正例ポイント（label=1）
   - 負例ポイント（label=0）
   - 相対座標: [0, 1]範囲

2. **ボックスプロンプト**
   - 形式: [x1, y1, x2, y2]
   - 相対座標に変換: [x1/W, y1/H, x2/W, y2/H]
   - ボックスコーナーをポイントとして処理

3. **マスクプロンプト**
   - バイナリテンソル
   - 解像度: オリジナル画像サイズ
   - SimpleMaskEncoderでエンコード

4. **テキストプロンプト**
   - VETextEncoderで処理
   - トークナイズ → 埋め込み → 特徴抽出

---

## 5. データ入出力関係

### 5.1 サポートされるデータセット

| データセット | 特徴 | 実行スクリプト |
|------------|------|--------------|
| **LaSOT** | 280クラス、1400シーケンス | `run_lasot.py` |
| **LaSOT Extension** | LaSOTの拡張版 | `run_lasotext.py` |
| **TNL2K** | 自然言語アノテーション | `run_tnl2k.py` |
| **GOT-10k** | 10kシーケンス | `run_got10k.py` |
| **TrackingNet** | 大規模データセット | `run_trackingnet.py` |
| **DiDi** | 歪み不変トラッキング | `run_didi.py` |
| **LaToT** | 長時間トラッキング | `run_latot.py` |
| **VOT2020** | VOTチャレンジ2020 | `vot20.py` |
| **VOT2022** | VOTチャレンジ2022 | `vot22.py` |
| **VOTS2024** | VOTショートターム2024 | `vot24.py` |

### 5.2 データローダー（`utils/dataset_utils.py`）

**実装されたデータセットクラス:**
- `LasotDataset`
- `GOTDataset`
- `TNL2KDataset`
- `TrackingNetDataset`
- `LaToTDataset`
- `LasotExtDataset`

**共通機能:**
- 遅延読み込み（PIL Image）
- グラウンドトゥルースボックス/マスクの読み込み
- シーケンス単位のイテレーション
- パス設定（`config.yaml`から）

### 5.3 入力パイプライン

```
┌─────────────────────────────────────────────────────────────┐
│ 1. データセット読み込み                                       │
│    - config.yamlからパス取得                                 │
│    - データセットクラスのインスタンス化                      │
│    - シーケンスリストの取得                                  │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. フレーム読み込み（PIL Image）                             │
│    - RGB変換                                                 │
│    - グラウンドトゥルース取得（ボックス/マスク）             │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. 前処理（tracker.py: _prepare_image）                      │
│    - np.array変換 (H, W, 3)                                  │
│    - torch.Tensor変換                                        │
│    - permute (3, H, W) → (C, H, W)                          │
│    - float化 / 255.0                                         │
│    - リサイズ (1008, 1008)                                   │
│    - 正規化 (mean, std)                                      │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. プロンプト初期化（フレーム0）                              │
│    【ボックスの場合】                                        │
│    - 相対座標変換: [x/W, y/H, (x+w)/W, (y+h)/H]              │
│    - add_new_points_or_box()呼び出し                         │
│    - 初期マスク取得                                          │
│                                                              │
│    【マスクの場合】                                          │
│    - torch.Tensor変換                                        │
│    - add_new_mask()呼び出し                                  │
│    - メモリエンコーディング                                  │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 5. メモリバンクの初期化                                      │
│    - inference_state["output_dict"]                          │
│    - cond_frame_outputs[0] = 初期出力                        │
│    - メモリエンコーダーで特徴抽出                            │
└─────────────────────────────────────────────────────────────┘
```

### 5.4 出力パイプライン

```
┌─────────────────────────────────────────────────────────────┐
│ 1. トラッキング実行（フレームt）                              │
│    - propagate_in_video()                                    │
│    - メモリ検索とクロスアテンション                          │
│    - マスク予測                                              │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. マスク後処理                                              │
│    - 閾値処理 (> 0.0)                                        │
│    - float → uint8変換                                       │
│    - CPU転送                                                 │
│    - 最大連結成分の抽出（オプション）                        │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. ボックス抽出（utils/utils.py: mask2box）                  │
│    - 非ゼロピクセルの検出                                    │
│    - バウンディングボックス計算                              │
│    - 形式: [x, y, w, h]                                      │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. 結果保存                                                  │
│    - テキストファイル（1行/フレーム）                        │
│    - フォーマット: "x,y,w,h" または "x y w h"                │
│    - 出力ディレクトリ: <tracker_name>/<dataset>/<sequence>/  │
└─────────────────────────────────────────────────────────────┘
```

### 5.5 推論状態の構造（`inference_state`）

```python
inference_state = {
    # ビデオ情報
    "images": {frame_idx: tensor},  # フレームバッファ
    "num_frames": int,               # 総フレーム数
    "video_height": int,             # オリジナル高さ
    "video_width": int,              # オリジナル幅

    # デバイス設定
    "device": torch.device,          # 計算デバイス
    "storage_device": torch.device,  # ストレージデバイス
    "offload_video_to_cpu": bool,    # CPUオフロード
    "offload_state_to_cpu": bool,    # 状態オフロード

    # オブジェクト管理
    "obj_id_to_idx": OrderedDict,    # ID → インデックス
    "obj_idx_to_id": OrderedDict,    # インデックス → ID
    "obj_ids": list,                 # オブジェクトIDリスト

    # プロンプト入力
    "point_inputs_per_obj": {obj_idx: {frame_idx: points}},
    "mask_inputs_per_obj": {obj_idx: {frame_idx: masks}},

    # トラッキング結果
    "output_dict": {
        "cond_frame_outputs": {frame_idx: output},     # Conditioning
        "non_cond_frame_outputs": {frame_idx: output}, # Non-conditioning
    },

    # メモリとキャッシュ
    "cached_features": {},           # 特徴キャッシュ
    "constants": {},                 # 定数

    # メタデータ
    "tracking_has_started": bool,    # トラッキング開始フラグ
    "frames_already_tracked": {},    # トラッキング済みフレーム
    "consolidated_frame_inds": {},   # 統合済みフレーム
}
```

---

## 6. 処理の流れ

### 6.1 初期化フェーズ

```python
# 1. トラッカーの構築
tracker = DAM4SAMTracker(tracker_name="sam3")

# 2. SAM3モデルのビルド
sam3_model = build_sam3_video_model()
tracker.predictor = sam3_model.tracker
tracker.predictor.backbone = sam3_model.detector.backbone

# 3. 推論状態の初期化
tracker.initialize(
    image=first_frame,      # PIL Image
    init_mask=None,         # オプション
    bbox=[x, y, w, h]       # 初期ボックス
)

# 内部処理:
# - inference_stateの作成
# - 画像の前処理とバッファ追加
# - プロンプトのエンコーディング
# - 初期マスクの予測
# - メモリバンクへの追加
```

### 6.2 トラッキングループ

```python
for frame_idx, frame in enumerate(video_frames[1:], start=1):
    # 1. フレームのトラッキング
    outputs = tracker.track(frame)

    # 内部処理:
    # a. 画像の前処理
    prepared_img = tracker._prepare_image(frame)

    # b. フレーム番号の更新
    tracker.frame_index += 1

    # c. inference_stateの更新
    inference_state["images"][frame_index] = prepared_img
    inference_state["num_frames"] = frame_index + 1

    # d. propagate_in_video()の実行
    for _, _, _, video_res_masks, _ in predictor.propagate_in_video(
        inference_state=inference_state,
        start_frame_idx=frame_index,
        max_frame_num_to_track=0,
        reverse=False,
    ):
        # e. マスクの取得と後処理
        out_mask = (video_res_masks[0, 0] > 0).float().cpu().numpy()

    # f. バッファのクリーンアップ
    inference_state["images"].pop(frame_index)

    # 2. 結果の取得
    pred_mask = outputs['pred_mask']  # uint8 numpy array

    # 3. ボックスの抽出
    pred_bbox = mask2box(pred_mask)

    # 4. 結果の保存
    save_prediction(pred_bbox, output_file)
```

### 6.3 propagate_in_video()の詳細

```
┌─────────────────────────────────────────────────────────────┐
│ 1. 特徴抽出（_get_image_feature）                            │
│    - ViTバックボーンで視覚特徴抽出                           │
│    - マルチスケール特徴マップ生成                            │
│    - 位置エンコーディング追加                                │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. メモリ検索（_get_tracking_query_and_memory）              │
│    - メモリバンクから関連フレーム選択                        │
│    - 最大7フレーム（num_maskmem）                            │
│    - 時間的ストライド考慮                                    │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. クロスアテンション（_track_step）                          │
│    - 現在フレーム ← メモリフレーム                           │
│    - セルフアテンション                                      │
│    - フィードフォワードネットワーク                          │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. マスクデコーディング                                      │
│    - TransformerDecoderで予測                                │
│    - ピクセルデコーダーでアップサンプリング                  │
│    - 最終マスク生成                                          │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 5. メモリ更新                                                │
│    - 予測マスクをエンコード（SimpleMaskEncoder）             │
│    - メモリバンクに追加（選択的）                            │
│    - 古いメモリの削除（FIFO）                                │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 6. 結果の返却                                                │
│    - frame_idx, obj_ids, masks を yield                      │
└─────────────────────────────────────────────────────────────┘
```

### 6.4 メモリ管理戦略

**Conditioningフレーム vs Non-conditioningフレーム:**

- **Conditioningフレーム**: ユーザープロンプトを受け取ったフレーム
  - 初期フレーム（フレーム0）
  - インタラクティブに修正されたフレーム
  - 高優先度でメモリに保持

- **Non-conditioningフレーム**: 自動トラッキングフレーム
  - propagate_in_video()で予測されたフレーム
  - 選択的にメモリに追加
  - 古いフレームは削除される可能性

**メモリ選択アルゴリズム:**
```python
# 最新の num_maskmem (7) フレームを選択
memory_frames = sorted_frames[-num_maskmem:]

# Conditioningフレームは常に含める
if frame_0 not in memory_frames:
    memory_frames = [frame_0] + memory_frames[:-1]
```

### 6.5 実行スクリプトの標準フロー（例: `run_lasot.py`）

```python
# 1. 設定の読み込み
with open("config.yaml") as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

# 2. シードの設定
seed = config["seed"]
random.seed(seed)
torch.manual_seed(seed)

# 3. トラッカーの初期化
tracker = DAM4SAMTracker(tracker_name="sam3")

# 4. データセットの読み込み
dataset = LasotDataset(config["lasot_dataset_path"])

# 5. シーケンス単位の処理
for sequence in dataset:
    # 5.1 出力ディレクトリの作成
    output_dir = f"results/{tracker_name}/lasot/{sequence.name}"
    os.makedirs(output_dir, exist_ok=True)

    # 5.2 初期化
    first_frame = sequence.frames[0]
    gt_bbox = sequence.ground_truth[0]
    tracker.initialize(first_frame, bbox=gt_bbox)

    # 5.3 トラッキングループ
    predictions = [gt_bbox]  # フレーム0はGT
    for frame in sequence.frames[1:]:
        outputs = tracker.track(frame)
        pred_bbox = mask2box(outputs['pred_mask'])
        predictions.append(pred_bbox)

    # 5.4 結果の保存
    save_results(predictions, output_dir)

# 6. 評価（オプション）
# - 各データセットの評価ツールを使用
# - 精度、ロバスト性、EAOなどを計算
```

---

## 7. トラッカー別の特徴

### 7.1 Baseline（標準SAM3）

**ファイル:** `baseline/tracker.py`

**特徴:**
- 純粋なSAM3トラッカー
- `apply_temporal_disambiguation=True`（デフォルト）
- 標準的なメモリ管理
- 他のトラッカーの基準となる実装

**設定:**
```python
sam3_model = build_sam3_video_model()
self.predictor = sam3_model.tracker
self.predictor.backbone = sam3_model.detector.backbone
```

### 7.2 DAM4SAM-3（動的関係モデリング）

**ファイル:** `DAM4SAM-3/tracker.py`

**主な変更点:**
```python
# Line 62
apply_temporal_disambiguation=False  # Baselineと異なる

# Line 111: 追加の状態変数
inference_state["adds_in_drm_per_obj"] = {}
```

**特徴:**
- DRM（Dynamic Relation Modeling）を追加
- メモリインデックスの動的管理
- オブジェクトごとのDRM状態を保持

**DRM機能:**
- オブジェクト間の関係をモデリング
- 時間的一貫性の向上
- オクルージョンへの対応強化

### 7.3 HiM2SAM-3（階層的マッチング）

**ファイル:** `HiM2SAM-3/tracker.py`

**追加の状態変数（Lines 142-145）:**
```python
inference_state["mem_indx"] = {}           # メモリインデックス
inference_state["valid_mask_indx"] = {}    # 有効マスクインデックス
inference_state["reset_cot_indx"] = {}     # CoTリセットカウンター
```

**特徴:**
- Chain-of-Thought（CoT）リセット機構
- ポイントトラッカー統合
- 階層的なマッチング戦略
- より細かいメモリ管理

**ユースケース:**
- 長時間トラッキング
- 複雑なシーン
- 頻繁なオクルージョン

### 7.4 SAMITE-3（時間的エンコーディング）

**ファイル:** `SAMITE-3/tracker.py`

**追加のArgsクラス（Lines 36-44）:**
```python
class Args:
    max_num_indices: int = 30          # 候補前フレーム数
    selection_strategy: str = "s2l_pos_feat_v2"  # 選択戦略
    bias_mode: str = "kalman_pos"      # バイアスモード
    alpha: float = 0.3                 # 融合重み
    num_maskmem: int = 7              # メモリフレーム数
```

**特徴:**
- フレーム選択戦略のカスタマイズ
- Kalmanフィルターベースのバイアス
- クロスアテンションの融合制御
- `strict_state_dict_loading=False`（Line 74）

**フレーム選択戦略:**
- `s2l_pos_feat_v2`: Short-to-Long with Positive Features v2
- 最大30の候補フレームから最適な7フレームを選択
- 位置特徴ベースの重要度スコアリング

### 7.5 SAMURAI-3（推論強化）

**ファイル:** `SAMURAI-3/tracker.py`

**特徴:**
- Baselineに類似
- SAMURAI論文の手法に特化したチューニング
- 時間的推論の強化
- より洗練されたプロンプト処理

### 7.6 SAM3Long（長時間ビデオ）

**特徴:**
- SAM2Longの適応版
- 長時間ビデオセグメンテーション
- 拡張メモリ管理
- 効率的なフレーム処理

### 7.7 トラッカー比較表

| トラッカー | 時間的曖昧性除去 | 追加状態 | フレーム選択 | 主な用途 |
|-----------|----------------|---------|-------------|---------|
| **Baseline** | ✓ | - | 標準 | 汎用ベンチマーク |
| **DAM4SAM-3** | ✗ | DRM状態 | 標準 | 動的シーン |
| **SAMURAI-3** | ✓ | - | 標準 | 推論タスク |
| **HiM2SAM-3** | ✓ | CoTカウンター | 階層的 | 長時間/複雑 |
| **SAMITE-3** | ✓ | 選択戦略 | カスタム(30→7) | 効率重視 |
| **SAM3Long** | ✓ | 拡張メモリ | 長距離 | 長時間ビデオ |

---

## 8. 依存関係とライブラリ

### 8.1 コア依存関係

**深層学習フレームワーク:**
```python
torch >= 2.0.0           # PyTorchコア
torchvision >= 0.15.0    # 画像変換とオペレーション
```

**数値計算:**
```python
numpy >= 1.21.0          # 数値演算
scipy                    # 科学計算（評価用）
```

**画像処理:**
```python
Pillow (PIL)            # 画像I/O
opencv-python (cv2)     # 連結成分、画像処理
```

### 8.2 モデル固有の依存関係

**Hugging Face統合:**
```python
huggingface_hub         # モデルチェックポイントのダウンロード
```

**ファイルI/O:**
```python
iopath                  # ファイルI/O抽象化
```

**Vision Transformer:**
```python
timm                    # DropPath, Mlpなどのレイヤー
```

### 8.3 評価ツール

**VOT統合:**
```python
vot-toolkit             # VOTベンチマーク統合
vot-trax                # VOT通信プロトコル
```

**カスタム評価（`sam3/eval/`）:**
- `hota_eval/`: HOTA評価
- `teta_eval/`: TETA評価
- `coco_eval/`: COCO評価
- `saco_veval/`: SACO VEval

### 8.4 ユーティリティ

**設定管理:**
```python
PyYAML                  # YAMLパース
```

**プログレスバー:**
```python
tqdm                    # プログレス表示
```

**オプショナル:**
```python
sam2                    # SAM2/SAM2.1ベースライン比較
```

### 8.5 requirements.txtの推奨内容

```text
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.21.0
Pillow>=9.0.0
opencv-python>=4.5.0
huggingface-hub>=0.16.0
iopath>=0.1.10
timm>=0.9.0
PyYAML>=6.0
tqdm>=4.65.0
scipy>=1.9.0
vot-toolkit>=0.5.0
```

---

## 9. 評価とベンチマーク

### 9.1 評価メトリクス

**ビジュアルオブジェクトトラッキング（VOT）:**
- **Accuracy**: マスク/ボックスのIoU
- **Robustness**: 失敗回数
- **EAO**: Expected Average Overlap

**LaSOT/TrackingNet:**
- **Success**: IoU閾値ごとの成功率
- **Precision**: 中心点誤差
- **Normalized Precision**: 正規化精度

**GOT-10k:**
- **AO**: Average Overlap
- **SR0.5**: Success Rate at IoU=0.5
- **SR0.75**: Success Rate at IoU=0.75

### 9.2 ベンチマーク実行

**標準的な実行:**
```bash
# LaSOT
cd baseline
python run_lasot.py

# TNL2K
python run_tnl2k.py

# GOT-10k
python run_got10k.py

# VOT2024
python vot24.py
```

**結果の保存先:**
```
results/
├── baseline/
│   ├── lasot/
│   │   └── <sequence_name>/
│   │       └── <sequence_name>.txt
│   ├── tnl2k/
│   └── got10k/
├── DAM4SAM-3/
└── ...
```

### 9.3 性能比較

**README.mdのパフォーマンステーブル:**
![Performance table](../assets/table1.png)

主要な指標:
- 各トラッカーの複数データセットでの性能
- SAM2からSAM3への改善度
- トラッカー固有の強み

### 9.4 評価ツールキット

**HOTA評価（`sam3/eval/hota_eval/`）:**
- Higher Order Tracking Accuracy
- 検出とアソシエーションの統合メトリクス

**COCO評価（`sam3/eval/coco_eval/`）:**
- AP（Average Precision）
- マスクベースの評価

**カスタムメトリクス:**
```python
# 例: LaSOT評価
from sam3.eval import lasot_eval
results = lasot_eval.evaluate(predictions, ground_truth)
print(f"Success: {results['success']}")
print(f"Precision: {results['precision']}")
print(f"Norm Precision: {results['norm_precision']}")
```

---

## 付録

### A. 主要ファイル一覧

**モデルコア:**
- `sam3/model_builder.py`: モデル構築
- `sam3/model/vitdet.py`: ViTバックボーン
- `sam3/model/text_encoder_ve.py`: テキストエンコーダー
- `sam3/model/vl_combiner.py`: VLバックボーン
- `sam3/model/encoder.py`: Transformerエンコーダー
- `sam3/model/decoder.py`: Transformerデコーダー
- `sam3/model/memory.py`: メモリシステム
- `sam3/model/sam3_tracking_predictor.py`: トラッカー予測器
- `sam3/model/sam3_tracker_base.py`: トラッカーベース

**ユーティリティ:**
- `utils/dataset_utils.py`: データセットローダー
- `utils/utils.py`: 汎用ユーティリティ
- `utils/vot_utils.py`: VOT統合

**実行スクリプト:**
- `run_lasot.py`, `run_tnl2k.py`, `run_got10k.py`, など
- `vot20.py`, `vot22.py`, `vot24.py`

### B. 設定ファイル（config.yaml）

```yaml
seed: 0
didi_dataset_path: ""
lasot_dataset_path: "/path/to/LaSOT"
lasot_ext_dataset_path: "/path/to/LaSOTExtension"
got_10k_dataset_path: "/path/to/GOT-10k"
tnl2k_dataset_path: "/path/to/TNL2K"
trackingnet_dataset_path: "/path/to/TrackingNet"
latot_dataset_path: "/path/to/LaToT"
box_datasets_gt_masks_path: "/path/to/gt_masks"
```

### C. チェックポイントとモデル

**Hugging Faceからのダウンロード:**
```python
from huggingface_hub import hf_hub_download

checkpoint = hf_hub_download(
    repo_id="facebook/sam3-hiera-large",
    filename="sam3_hiera_large.pt",
)
```

**ローカルチェックポイント:**
- `checkpoints/sam3_hiera_large.pt`
- モデル重みとオプティマイザー状態を含む

### D. トラブルシューティング

**一般的な問題:**

1. **メモリ不足:**
   - `offload_video_to_cpu=True`を設定
   - `offload_state_to_cpu=True`を設定
   - バッチサイズを削減

2. **CUDA Out of Memory:**
   - より小さなモデルを使用（Tiny/Small）
   - 入力解像度を下げる（非推奨）
   - torch.cuda.empty_cache()を呼び出す

3. **遅い推論速度:**
   - GPUが使用されているか確認
   - torch.compile()を使用（PyTorch 2.0+）
   - bfloat16精度を使用

4. **不正確なトラッキング:**
   - より良い初期プロンプトを提供
   - メモリフレーム数を増やす
   - 異なるトラッカーを試す

### E. ベストプラクティス

**トラッキングの最適化:**
1. 高品質な初期プロンプトを提供
2. 複雑なシーンではHiM2SAM-3を使用
3. 長時間ビデオではSAM3Longを使用
4. 効率重視の場合はSAMITE-3を検討

**メモリ管理:**
1. 使用しないフレームは削除
2. offload optionsを適切に設定
3. メモリプロファイリングを実施

**評価:**
1. 複数のシードで実行
2. 標準的な評価プロトコルに従う
3. 公平な比較のために同じデータセット分割を使用

---

## まとめ

SAM3 Tracking Zooは、最先端のビジュアルオブジェクトトラッキングのための包括的なフレームワークです。主な利点:

1. **統一アーキテクチャ**: 一貫したインターフェースで複数のトラッカー
2. **柔軟性**: 様々なユースケースに対応
3. **拡張性**: 新しいトラッカーの追加が容易
4. **再現性**: 標準化された評価パイプライン

このドキュメントは、プロジェクトの完全な理解と効果的な使用のための参照として役立ちます。

---

**最終更新**: 2025-12-29
**ドキュメントバージョン**: 1.0
