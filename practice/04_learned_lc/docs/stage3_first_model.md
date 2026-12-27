# 第 3 階段：第一個模型

> 對應 ROADMAP 第 3 階段。上一階段：[第 2 階段：評估與 baseline](stage2_eval_baseline.md)，下一階段：第 4 階段（實驗迭代）。

**狀態：第一個模型訓練完成（`runs/first_model`）。** 還沒贏 SC：Val R@1 0.832 vs SC 0.898，反向 0.380 vs 0.617。但放寬到 15 m，反向是模型贏（0.719 vs 0.664）：**模型認得出地方，定位不夠準**。原因和下一步見「第一次訓練的結果」。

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

    subgraph S3["第 3 階段（進行中）"]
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

**sampler 只負責選資料，不給 label。** PK sampler 保證每個 anchor 在 batch 裡有 K−1 個 positive，batch-hard 才有東西可以挑。label 是 loss 用 64 × 64 的 GT 距離當場算的：< 10 m 是 positive、> 25 m 是 negative、中間忽略。分組資訊完全不用。

不能用「同組就是 positive」：同一個 anchor 的兩個 positive 可能在它的兩邊，彼此相距最多 20 m。實例（KAIST01 + KAIST02）：A2、A3 離 anchor 9.6 m、7.7 m，彼此卻相距 17.3 m，落在忽略區。

64 幀在 loss 裡**輪流當 anchor**，sampler 挑的「anchor」到了 loss 沒有特殊地位。模型本身也不知道誰是 anchor：每張 BEV 各自經過同一個模型，`xy` 只送進 loss。

這是 **metric learning**，不是分類：模型輸出向量，不是類別機率，所以遇到沒去過的地點（DCC01）也能比。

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

## 資料切分

| 用途 | 序列 | 幀數 | labels |
|---|---|---|---|
| Train | KAIST01、KAIST03、Riverside01 | 9825 | `train_KAIST`（6796）、`train_Riverside`（3029） |
| Val（選 `best.pt`） | **KAIST02 單序列**：自己的回訪，協定跟 DCC01 測試一樣；1492 個回訪，其中反向 366 個 | 3304 | 不需要（評估只用 GT 位置） |
| Val（參考） | KAIST02 → KAIST01/03 跨 session | | |
| Test | DCC01（之後加 DCC02/03） | 2453 | 只在第 4 階段結束時跑一次 |

- 原本驗證集是 KAIST03 跨 session，但它太簡單（見「驗證集太簡單」），改成 KAIST02 單序列。下面 PK sampler 的實測數字是改之前、用舊訓練集量的。
- **Riverside01 沒有跨序列的正樣本**（Riverside02/03 還沒下載），只能用同一趟裡相隔 ≥ 30 秒的回訪。
- 所有序列共用 UTM 座標，KAIST 和 Riverside 最近 29 m、沒有 < 25 m 的配對，所以合併後直接用 GT 距離當 label，不需要另外的地點 ID。

---

## PK sampler 怎麼選（`lc/dataset.py`）

每個 epoch：

1. **合格 anchor**：至少有 K−1 = 3 個「好的」正樣本，也就是其他序列的，或同序列但相隔 ≥ 30 秒的。9648 幀裡有 9358 幀合格。
2. **打亂後依序貪婪地收**：跟這個 batch 已收的 anchor 都 > 25 m 才收，用 `nonneg` 列表查表；太近的留給之後的 batch。
3. **每個 anchor 補 3 個正樣本**：其他序列 → 同序列 ≥ 30 秒；預設不用同一趟的前後幀。

batch 大小 64 = P × K = 16 × 4：
- K = 4：好的正樣本有限，K 太大會被迫用前後幀。
- P = 16：每個 anchor 有 60 個 negative 可以挑。
- 這是行人重識別最常見的 PK 設定。

anchor 兩兩 > 25 m，正樣本離 anchor < 10 m，所以只要 25 > 2 × 10，同一幀不可能在一個 batch 出現兩次。

**實測（train，seed 0，一個 epoch）：**

| 項目 | 結果 |
|---|---|
| batch 數 / epoch | 584 |
| anchor 兩兩最小距離 | 25.0 m（> 25 m，因為 `nonneg` 含 25 m 整） |
| 正樣本離 anchor | 最大 10.0 m、中位數 5.5 m |
| 正樣本種類 | 跨序列 68.7%、同序列回訪 31.3%、前後幀 0% |
| 同一 batch 重複幀 | 0 |
| Riverside 佔 anchor 比例 | 31.3%（佔資料 31.4%，沒有偏） |
| 每列標籤（共 63 個其他幀） | positive 2.60、negative 59.92、忽略 0.48 |
| DataLoader（6 workers） | 0.11 s / batch |

每列 positive 平均 2.60 < 3：同組裡有些配對落在忽略區（上面 A2–A3 的情況）。

---

## 已完成的部分

| 檔案 | 內容 |
|---|---|
| `lc/dataset.py` | `LabelPool` 合併多個 labels 檔並平移 CSR 編號；`BevDataset` 回傳 `bev` (3,200,200) float32、`xy` (2,) **float64**、`index`、`seq_id`；`PKSampler` |
| `lc/loss.py` | `gt_masks`（GT 距離 → positive / negative mask，要求 float64）；`batch_hard_triplet`（margin 0.2，在 fp32 算，回傳 TensorBoard 要的平均距離） |
| `lc/model.py` | `GeM`（p 可學，在 fp32 算）；`PlaceNet`：ResNet18 → GeM → FC 512→256 → L2；`param_groups` 分 backbone / head 學習率 |
| `tests/test_stage3.py` | GT mask 的忽略區、手算例子 0.9 / 0.7 → 0.4、梯度有限、GeM 介於平均和最大之間、輸出形狀和長度、真實 labels 上的 sampler 性質 |

**模型實測（RTX 3070 Ti，batch 64，AMP，隨機初始化）：** 一個訓練 step 0.036 s，GPU 記憶體峰值 **0.81 GB**（先前估 2–3 GB，實際小很多），參數 11.3 M。

**踩到的坑：**
- **嵌入距離不用 `torch.cdist`**，改寫成 `sqrt(clamp(2 − 2cos))`。對角線距離是 0，sqrt 在 0 的斜率是無限大，clamp 之後梯度才有限。
- **GeM 的 x^p 會溢位**：AMP 的 fp16 很快就爆，所以先轉 fp32；但 fp32 也有上限，9⁵⁰ ≈ 5e47 已經超過 3.4e38。p 正常會停在 3 左右，TensorBoard 要記 p。
- **測試要清掉 ROS 的 PYTHONPATH**：`PYTHONPATH= ~/AI_ws/venv_dl/bin/python -m pytest`，否則 launch_testing 的 pytest plugin 會載入失敗。
- **ImageNet 權重**：`resnet18-f37072fd.pth`（45 MB，SHA256 開頭與檔名一致）在 `~/.cache/torch/hub/checkpoints/`。已確認第一層是 RGB 濾波器的平均，其他層原樣複製。

**還沒訓練時的起點（train 前 10 個 batch，eval 模式）：**

| 初始化 | loss | positive 平均距離 | negative 平均距離 | 最難 pos / 最難 neg |
|---|---|---|---|---|
| ImageNet 預訓練 | 0.189 | 0.320 | 0.510 | 0.363 / 0.377 |
| 隨機 | 0.196 | 0.056 | 0.097 | 0.064 / 0.068 |

- 預訓練的特徵**還沒訓練就已經分得出遠近**：平均來說 positive 0.32 < negative 0.51。
- 隨機初始化的 64 個向量幾乎擠在同一點，距離都 < 0.1。
- 兩者 loss 差不多（約 0.19 ≈ margin 0.2），因為**最難的**配對兩邊都幾乎一樣近。只看 loss 看不出差別，所以 TensorBoard 要同時記平均距離。

---

## `scripts/train.py`

```bash
PYTHONPATH= ~/AI_ws/venv_dl/bin/python scripts/train.py --exp overfit --overfit 300   # debug 步驟 1
PYTHONPATH= ~/AI_ws/venv_dl/bin/python scripts/train.py --exp smoke --max-steps 100   # 端到端檢查
PYTHONPATH= ~/AI_ws/venv_dl/bin/python scripts/train.py --exp first_model             # 完整訓練
```

- 輸出在 `runs/<exp>/`：`config.yaml`、`tb/`（TensorBoard）、`metrics.jsonl`（每個 epoch 一行）、`last.pt`、`best.pt`（Val R@1 最高的那個）。
- 超參數都在 `configs/base.yaml` 的 `model`、`train`、`val`。學習率先用固定值，不加 scheduler，第 4 階段再試。
- 驗證：`CrossSessionVal`。用 query 序列的每一幀，在 database 序列裡找最近的向量，協定是 `lc/evaluate.py` 的 `gt_cross_session`，跨 session 不需要 30 秒的時間間隔。R@1% 的 K 是 database 的 1%。
- `lc/infer.py`：`embed_files` 進入前會切到 **eval 模式**，讓 BatchNorm 用累積的統計值，結束後切回原本的模式；`knn` 在 GPU 上暴力搜尋。
- BEV 用 float16 從 DataLoader 傳到 GPU 再轉 float32，傳輸量少一半。

### Overfit 測試（debug 步驟 1）：通過

同一個 batch 訓練 300 步：

| step | loss | active | positive 平均距離 | negative 平均距離 |
|---|---|---|---|---|
| 0 | 0.209 | 100% | 0.549 | 0.664 |
| 25 | **0.000** | 0% | 0.363 | 1.127 |
| 299 | 0.000 | 0% | 0.337 | 1.093 |

- 25 步內 loss 就到 0，資料、loss、optimizer 的串接是對的。
- loss 到 0 之後距離就不再變：triplet loss 是 hinge，所有 anchor 都滿足 margin 0.2 之後梯度就是 0，所以不會繼續把 positive 拉到 0。
- 同一個 batch 換成 eval 模式，loss 也是 0。300 步之後 BN 的累積統計值已經收斂到這個 batch 的值，所以兩種模式一樣。
- 注意 step 0 的距離（0.549 / 0.664）跟前面 eval 模式量的（0.32 / 0.51）不一樣：train 模式的 BN 用的是這個 batch 自己的統計值，eval 模式用的是 ImageNet 累積的值。

### Smoke test：100 步

一個 epoch 584 步，約 **30 秒**（每步約 0.05 s）；一次驗證約 3 秒。完整 30 個 epoch 估計約 15 分鐘。

### 驗證集太簡單（重要）

| 方法 | 驗證集 | 全部 R@1 | 同向 R@1 | 反向 R@1（n） |
|---|---|---|---|---|
| **模型（還沒訓練）** | KAIST03 → KAIST01/02 | **0.967** | 0.969 | 0.943（87） |
| 模型（訓練 100 步） | 同上 | 0.971 | 0.974 | 0.920（87） |
| **Scan Context** | 同上 | **0.995** | 0.996 | 0.989（87） |

**還沒訓練就 0.967，SC 更到 0.995**，這個驗證集分不出好壞。原因：
- 跨 session 時，GT 最近的那一幀中位數只差 **0.35 m**（p90 0.76 m），三次錄製都走同一條車道。
- 反向只有 87 個，而且 SC 也有 0.989，因為側向偏移很小。

用 `gt_revisits` 數各序列自己的回訪（單序列協定，跟 DCC01 測試一樣）：

| 序列 | 回訪 | 同向 | 反向 |
|---|---|---|---|
| KAIST01 | 1148 | 1036 | 103 |
| **KAIST02** | 1492 | 1118 | **366**（側向偏移中位數 2.94 m） |
| KAIST03 | 1708 | 1702 | 0 |
| Riverside01 | 1518 | 1518 | 0 |
| DCC01（test） | 1148 | 919 | 223 |

**SC 在 KAIST02 單序列：** 全部 0.898、同向 0.993、**反向 0.617**，跟 DCC01 的模式一樣：同向幾乎滿分，難的是反向。KAIST02 的單序列協定可以當一個有鑑別力的驗證集，代價是要把 KAIST02 移出訓練集。**已採用**：驗證集改成 KAIST02，訓練集改成 KAIST01、KAIST03、Riverside01。

---

## 第一次訓練的結果（`runs/first_model`，2026-12-27）

設定：`configs/base.yaml` 原樣，30 個 epoch，每個 epoch 601 步、約 25 秒 + 驗證 4 秒，總共約 15 分鐘。

### 數字（KAIST02 單序列，R@1）

| | 全部 | 同向（1118） | 反向（366） | 跨 session 全部 |
|---|---|---|---|---|
| Scan Context | **0.898** | **0.993** | **0.617** | 0.942 |
| 模型，還沒訓練（epoch 0） | 0.704 | 0.921 | 0.052 | 0.871 |
| 模型，`best.pt`（epoch 24） | 0.832 | 0.985 | 0.380 | 0.916 |
| 模型，最後一個 epoch（30） | 0.812 | 0.986 | 0.298 | 0.907 |

- 訓練有用：反向從 0.05 升到 0.38，同向從 0.92 升到 0.985。
- **還沒贏 SC**，差距幾乎都在反向。
- 反向的 R@1 每個 epoch 在 0.24–0.38 之間跳，不穩定。`best.pt` 挑到的 0.380 有一部分是運氣。

### 訓練 loss 在第 2 個 epoch 就幾乎是 0

| epoch | loss | positive 平均距離 | negative 平均距離 |
|---|---|---|---|
| 1 | 0.0168 | 0.442 | 1.317 |
| 2 | 0.0024 | 0.370 | 1.348 |
| 30 | 0.0004 | 0.256 | 1.386 |

batch 裡幾乎所有 anchor 都已經滿足 margin，後面 28 個 epoch 的梯度很小。**訓練資料對模型來說太簡單**，見下面的原因。

### 診斷：反向的錯是「找對路、差十幾公尺」

**先排除「訓練時沒看過反向」：**
- sampler 抽到的正樣本有 **14.6% 是反向**（yaw 差 > 135°）。
- 訓練幀上，模型對反向正樣本的距離中位數 0.395，跟同向的 0.362 差不多。
- 所以訓練資料裡的反向，模型學會了。

**驗證集上，反向 query 的 top-1 錯在哪裡：**

| 項目 | 結果 |
|---|---|
| 錯的 top-1 離 query 多遠 | p10 6 m、**中位數 13 m**、p90 302 m |
| 錯的 top-1 的方向 | **74% 也是反向**（對向那一趟的幀），10% 同向 |
| 正確答案在整個資料庫的排名 | **中位數第 7 名**，p90 第 291 名 |

模型大多找到了**對的路、對的那一趟**，只是挑到往前或往後 6–20 m 的幀。

**放寬距離門檻，top-1 在 X m 內的比例（反向 / 同向）：**

| | 5 m | 10 m | 15 m | 25 m |
|---|---|---|---|---|
| 模型 | 0.380 / 0.985 | 0.626 / 0.999 | **0.719** / 1.000 | **0.765** / 1.000 |
| SC | **0.617** / 0.993 | 0.656 / 0.995 | 0.664 / 0.995 | 0.675 / 0.995 |

- **SC 是「要嘛很準、要嘛完全錯」**：從 5 m 放到 25 m 只多 6 個百分點。
- **模型是「認得出地方、但不夠準」**：放到 15 m，反向就贏 SC。

### 原因：label 跟評估標準不一致

- **訓練**：< 10 m 是 positive，**10–25 m 忽略**。
- **評估**：< 5 m 才算對。

模型從來沒有被要求分開「5 m 的幀」和「13 m 的幀」：13 m 的幀落在忽略區，不管距離多近都不罰。再加上 negative 至少 25 m 遠，而 batch 裡的 16 個地點是隨機挑的、彼此相距很遠，所以負樣本都很簡單，loss 很快就到 0。

同向沒有這個問題，原因是同向時，前後幾公尺的位移會直接平移 BEV 影像，模型容易分辨。反向時影像轉了 180°，模型只學到粗略的「這是同一段路」。

### 下一步（第 4 階段，一次改一個變數）

| # | 改動 | 預期 |
|---|---|---|
| 1 | **label 跟評估對齊**：positive < 5 m、negative > 10–15 m | 逼模型分開 13 m 的幀，反向 5 m 的 R@1 上升 |
| 2 | **hard negative**：每個 batch 放同一條路上相距 15–40 m 的幀當 negative | loss 不會那麼快到 0 |
| 3 | 隨機旋轉增強 | 讓反向不必全靠訓練資料裡那 14.6% |

---

## 照順序做的 debug 步驟

1. **拿一個 batch 訓練到 overfit**，loss 要接近 0。做不到就是資料管線或 loss 有 bug，不要往下走。
2. **TensorBoard 同時記正、負樣本的平均距離**，兩條線要分開。只看 loss 可能被騙：兩邊一起縮小，loss 也會下降。
3. **每個 epoch 在驗證集上算 R@1**，存最好的 checkpoint。前提是驗證集要分得出好壞，見上一節。

## 設計上的關鍵假設（來自第 2 階段）

| | Scan Context | 這個模型 |
|---|---|---|
| 側向平移 3.5 m（反向回訪的主因） | 弱：近處的 ring 整個換掉 | 預期較強：卷積 + GeM 對平移有一定容忍度 |
| 旋轉 180° | 強：平移 30 欄就好 | 弱：CNN 沒有旋轉不變性，只能從反向的正樣本學（第 4 階段再加旋轉增強） |

→ 要在**反向子集**上看模型能不能贏 SC。
