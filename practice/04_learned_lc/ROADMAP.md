# 學習式 Loop Closure 學習地圖

> 這是最初的計畫，保留原樣。實際走過的路線、資料切分和現況見 [docs/README.md](docs/README.md)。

**目的：** 用學習式 place recognition 打好 DL 基本功（資料、訓練、評估、debug），為之後的自駕感知（OpenPCDet / CenterPoint）鋪路。

**總時程：** 3 週（硬上限）
**完成條件：** 測試集的 Recall@1 超過 Scan Context，加上一張完整的實驗對照表。

**硬體：** RTX 3070 Ti 8 GB、31 GB RAM、約 220 GB 可用空間

---

## 資料集：MulRan

- 為 place recognition 設計：同一個地點有 01/02/03 多次錄製，可以練跨 session 的 loop。
- GT pose 是現成的（`global_pose.csv`），不用手動標註。
- `lio_slam_shaw` 本來就能跑 MulRan（`mulran_dcc_params.yaml`、`mulran_to_rosbag2.py`），第 5 階段可以直接接回 SLAM 做閉環驗證。

**資料切分（重要）：**

| 用途 | 序列 |
|---|---|
| Train | KAIST01–03、Riverside01–03 |
| Val | Riverside02 的一部分，或 KAIST03 |
| Test | **DCC01–03**：完全不拿來訓練，留給最後的 SLAM 閉環 demo |

> DCC 是 SLAM 已經在跑的場景，如果拿來訓練，最後的 demo 就是在作弊。

KITTI odometry（約 80 GB）是論文最常用的 benchmark，等想跟論文的數字比較時再下載。

---

## 第 0 階段：環境（約半天）

Driver 535 支援 CUDA 12.2，用 cu121 的 wheel 就可以。要用 venv 跟 ROS 的 Python 隔開：

```bash
python3 -m venv ~/AI_ws/venv_dl
source ~/AI_ws/venv_dl/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy scipy scikit-learn matplotlib tensorboard tqdm pyyaml
```

專案結構：

```
~/AI_ws/practice/04_learned_lc/
├── configs/             # 每次實驗一個 yaml
├── lc/
│   ├── mulran.py        # 讀 bin、pose 同步
│   ├── bev.py           # 點雲轉 BEV 張量
│   ├── dataset.py       # Dataset + PK sampler
│   ├── model.py         # backbone + GeM + head
│   ├── loss.py          # triplet loss / mining
│   ├── scan_context.py  # baseline
│   └── evaluate.py      # Recall@1, PR, F1max
├── scripts/             # preprocess.py / train.py / eval.py / visualize.py
└── experiments.md       # 實驗紀錄表
```

---

## 第 1 階段：資料管線（3–4 天）

這是最常被低估、也最能學到東西的一段。

1. **下載**：每個序列需要 Ouster 點雲和 `global_pose.csv`。MulRan 要在官網申請下載，下載前先確認每個序列的檔案大小。
2. **讀取點雲**：Ouster 的 `.bin` 是 float32 格式。先讀一幀出來，確認點數和欄位格式，不要直接假設。
3. **時間同步**：pose 和 scan 的頻率不一樣，要用時間戳插值（位置線性插值、旋轉用 slerp）。
4. **去掉重複幀**：每走 1–2 m 才保留一幀。停車時的幾百幀幾乎一模一樣，會污染訓練，也會讓評估數字虛高。
5. **BEV 投影並快取**：
   - 範圍 ±40 m，解析度 0.4 m/pixel，得到 200×200
   - 通道：max height、point density、mean intensity
   - 存成 float16 的 `.npy`，訓練時就不用每次重算
6. **建立標籤索引**：用 KD-tree 找出每幀的正樣本（GT 距離 < 10 m）和負樣本（> 25 m），10–25 m 之間的不使用。
7. **Sanity check**（不要省）：
   - 畫出所有序列的軌跡
   - 隨機看幾張 BEV
   - 把一組正樣本並排畫出來，確認肉眼看得出是同一個地方

**會學到：** 資料品質決定上限、時間同步、輸入表示的設計（跟 PointPillars 的 pseudo-image 是同一個概念）。

---

## 第 2 階段：先做評估和 baseline，再碰模型（2 天）

順序很重要：沒有評估工具，就無法判斷模型是好是壞。

- **評估協定**：
  - 同序列 loop：每個 query 只在 30 秒以前的資料庫裡搜尋，最近鄰在 GT 5 m 以內就算正確。
  - 跨 session：用 DCC02 去查 DCC01。
- **指標**：Recall@1、Recall@1%、PR curve、F1max。
- **Baseline**：用 Python 實作 Scan Context，大約 100 行（ring key 先篩選，再用 column shift 比對），順便練 numpy 向量化。
- **產出**：Scan Context 在 DCC 上的數字，寫進 `experiments.md` 的第一列。

---

## 第 3 階段：第一個模型（3–4 天）

**模型：**
- ResNet18，用 ImageNet 預訓練權重
- 第一層 conv 從 3 通道改成實際的通道數：權重取 RGB 三個通道的平均，再複製到每個通道
- GeM pooling，接 FC 輸出 256 維，最後做 L2 normalize

**訓練：**
- **PK sampler**：每個 batch 取 P 個地點，每個地點 K=2–4 幀，確保 batch 內一定有正樣本可以配對。
- **Loss**：batch-hard triplet，margin 0.2。
- **優化**：AdamW，backbone lr 1e-4、head lr 1e-3，開 AMP（mixed precision）。batch 大小在 32–64 之間，以實際 OOM 測試為準。

**照順序做的 debug 步驟：**
1. **先拿一個 batch 訓練到 overfit**，loss 要能接近 0。做不到就是 pipeline 有 bug，不要往下走。
2. TensorBoard 除了記 loss，也要記**正負樣本的平均距離**。這兩個數字分開才代表模型真的在學。
3. 每個 epoch 在 val 上算 Recall@1，存最好的 checkpoint。

---

## 第 4 階段：實驗迭代（3–4 天）

**一次只改一個變數**，每個實驗都記一列到 `experiments.md`：

| 實驗 | 要學的概念 |
|---|---|
| 直角座標 BEV vs 極座標 BEV | 輸入表示怎麼帶來旋轉不變性 |
| 有無隨機旋轉增強；另外單獨測反向回訪的子集 | data augmentation 和 invariance |
| GeM vs NetVLAD | pooling 和聚合方式 |
| batch-hard vs batch-all、不同 margin | metric learning 和 hard mining |
| 預訓練 vs 從頭訓練 | transfer learning |
| 拿掉 intensity 通道 | feature ablation |

**失敗案例分析：** 把 top-1 找錯的例子畫在軌跡圖上，再把 query 和錯誤配對的 BEV 並排看。通常會看到幾種典型：重複的結構、被大車遮擋、反向行駛。

**階段結束時：** 用測試集（DCC）只跑一次最終評估，不要拿測試集調參數。

---

## 第 5 階段（選做）：接回 SLAM 閉環

建議等進入感知階段、學 ONNX / TensorRT 的時候再做，兩件事一起學。

1. 匯出成 ONNX。
2. 在 `lio_slam_shaw` 寫 `LearnedLoopClosureDetector`，實作 `ILoopClosureDetector`，後面照樣用現有的 ICP 做驗證。
3. **檢查 C++ 跟 Python 的 BEV 前處理輸出完全一致**，這是部署時最常出 bug 的地方。
4. 在 DCC 的 bag 上跑完整 SLAM，跟 Scan Context 比較 ATE、誤判的 loop 數和推論耗時。

---

## 搭配閱讀（照順序，每篇只看方法和實驗設定）

1. **PointNetVLAD**：place recognition 的 benchmark 協定（10 m / 25 m 門檻）
2. **NetVLAD**：VLAD pooling 的原始論文
3. **OverlapNet / OverlapTransformer**：range image、yaw 不變性
4. **BEVPlace**：BEV 加旋轉不變性，跟這裡的做法最接近
5. **MinkLoc3D**：3D sparse conv 的做法（可留到感知階段）

---

## 時程總表

| 週 | 內容 | 產出 |
|---|---|---|
| 1 | 環境、資料管線、評估和 Scan Context baseline | 快取好的 BEV 資料集、baseline 數字 |
| 2 | 第一個模型、debug、能穩定訓練 | 第一版 Recall@1 |
| 3 | 實驗迭代、失敗分析、測試集最終評估 | `experiments.md` 對照表加上一段總結 |

**3 週一到就收尾，進入 OpenPCDet 和 CenterPoint，不要在這裡追 SOTA。**

---

## 之後的路線（參考）

1. 學習式 LC（本專案）：DL 基本功
2. LiDAR 3D 偵測：在 nuScenes 上跑 PointPillars / CenterPoint（OpenPCDet 或 mmdetection3d）
3. SLAM × 感知實驗：用自己的 SLAM pose 或加入 pose 雜訊做多幀累積，量化 pose 誤差對偵測 mAP 的影響
4. 地圖線：Argoverse 2 離線地圖自動標註，再接 MapTR 做線上地圖
5. 相機 BEV（BEVFormer / BEVFusion）、occupancy
