# 第 3 階段：第一個模型

> 對應 ROADMAP 第 3 階段。上一階段：[第 2 階段：評估與 baseline](stage2_eval_baseline.md)，下一階段：第 4 階段（實驗迭代）。

**狀態：設計中，程式還沒寫。** 下面的 pipeline 是預計的架構；標「待寫」的是要新增的檔案。

---

## Pipeline

### 全貌：資料 → 訓練 → 評估

```mermaid
flowchart TB
    subgraph S1["第 1 階段（已完成）"]
        RAW["MulRan 原始資料<br/>Ouster .bin + global_pose.csv"]
        PRE["preprocess.py<br/>keyframe 每 1.5 m 一幀"]
        BEV[("cache/SEQ/bev/*.npy<br/>3 × 200 × 200 float16")]
        LAB[("labels：build_labels.py<br/>正樣本 < 10 m<br/>負樣本 > 25 m")]
        RAW --> PRE --> BEV
        PRE --> LAB
    end

    subgraph S3["第 3 階段（待寫）"]
        DS["lc/dataset.py<br/>讀 BEV + PK sampler"]
        MODEL["lc/model.py<br/>ResNet18 + GeM + FC"]
        LOSS["lc/loss.py<br/>batch-hard triplet"]
        TRAIN["scripts/train.py<br/>AdamW + AMP"]
        CKPT[("runs/EXP/best.pt")]
        DS --> TRAIN
        MODEL --> TRAIN
        LOSS --> TRAIN
        TRAIN --> CKPT
    end

    subgraph S2["第 2 階段（已完成）"]
        EVAL["lc/evaluate.py<br/>R@1、R@1%、F1max<br/>同向 / 反向子集"]
    end

    BEV --> DS
    LAB --> DS
    CKPT --> EMB["每一幀算出<br/>256 維向量"]
    EMB --> EVAL
    SC["Scan Context<br/>baseline"] --> EVAL
    EVAL --> EXP[("experiments.md")]
```

### 模型：一張 BEV 怎麼變成一個指紋

```mermaid
flowchart LR
    IN["BEV<br/>3 × 200 × 200<br/>高度 / 密度 / 強度"]
    C1["第一層 conv<br/>RGB 權重取平均再複製"]
    RES["ResNet18 其餘層<br/>ImageNet 預訓練<br/>每層後面有 BatchNorm"]
    FM["特徵圖<br/>512 × 7 × 7"]
    GEM["GeM pooling<br/>(mean x^p)^(1/p)<br/>p 可學"]
    FC["FC<br/>512 → 256"]
    NORM["L2 正規化<br/>長度 = 1"]
    OUT["地點指紋<br/>256 維"]
    IN --> C1 --> RES --> FM --> GEM --> FC --> NORM --> OUT
```

- **backbone 學習率 1e-4**：第一層 conv 和 ResNet18 其餘層，小學習率，不要破壞預訓練權重。
- **head 學習率 1e-3**：GeM 和 FC，從頭學。

### 一個訓練 step

```mermaid
flowchart TB
    A["PK sampler<br/>抽 P 個 anchor，彼此相距 > 25 m"]
    B["每個 anchor 從正樣本列表再抽 K−1 幀<br/>盡量挑不同序列（跨 session）"]
    C["batch = P × K 張 BEV<br/>例如 16 × 4 = 64"]
    D["模型前向（AMP 混合精度）<br/>得到 64 個 256 維向量"]
    E["兩兩距離矩陣 64 × 64"]
    F["每個 anchor 挑最難的配對<br/>最遠的 positive、最近的 negative"]
    G["loss = max(0, d_ap − d_an + 0.2)"]
    H["反向傳播，AdamW 更新"]
    I["TensorBoard<br/>loss、正樣本平均距離、負樣本平均距離"]
    A --> B --> C --> D --> E --> F --> G --> H
    F --> I
```

同一組的 K 幀互為 positive，不同組的互為 negative。PK sampler 保證 batch 裡一定找得到 positive，batch-hard 才有東西可以挑。

### 每個 epoch 結束：驗證與存檔

```mermaid
flowchart LR
    V1["驗證集每一幀<br/>算 256 維向量"]
    V2["query 在資料庫向量裡<br/>找最近的"]
    V3["evaluate.py<br/>Val R@1"]
    V4{"比目前最好的高？"}
    V5[("存 best.pt")]
    V6["繼續下一個 epoch"]
    V1 --> V2 --> V3 --> V4
    V4 -- 是 --> V5 --> V6
    V4 -- 否 --> V6
```

---

## 資料切分（暫定）

| 用途 | 序列 | 狀態 |
|---|---|---|
| Train | KAIST01、Riverside01 | BEV 已快取 |
| Val | **KAIST02**（暫代 KAIST03）：用 KAIST02 查 KAIST01，做跨 session 配對 | BEV 已快取；KAIST03 下載後再換回來 |
| Test | DCC01（之後加 DCC02/03） | 只在第 4 階段結束時跑一次 |

KAIST03 在 ROADMAP 裡的角色是「看過的地點、沒看過的那一次錄製」，KAIST02 可以暫時扮演同樣的角色。代價是訓練資料少了約 3300 幀。

---

## 照順序做的 debug 步驟

1. **拿一個 batch 訓練到 overfit**，loss 要接近 0。做不到就是資料管線或 loss 有 bug，不要往下走。
2. **TensorBoard 同時記正、負樣本的平均距離**，兩條線要分開。只看 loss 可能被騙：兩邊一起縮小，loss 也會下降。
3. **每個 epoch 在驗證集上算 R@1**，存最好的 checkpoint。

## 設計上的關鍵假設（來自第 2 階段）

| | Scan Context | 這個模型 |
|---|---|---|
| 側向平移 3.5 m（反向回訪的主因） | 弱：近處的 ring 整個換掉 | 預期較強：卷積 + GeM 對平移有一定容忍度 |
| 旋轉 180° | 強：平移 30 欄就好 | 弱：CNN 沒有旋轉不變性，只能從反向的正樣本學（第 4 階段再加旋轉增強） |

→ 要在**反向子集**上看模型能不能贏 SC。
