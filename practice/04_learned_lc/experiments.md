# 實驗紀錄

規則：一次只改一個變數；測試集（DCC）只在最後跑一次。從實驗 4 起用 last epoch，並列後 10 個 epoch 的平均（只看 best epoch 會偏樂觀）。

| # | 日期 | 方法 / 改動 | Config | Val R@1 | Val R@1% | Val F1max | 備註 |
|---|---|---|---|---|---|---|---|
| 0 | 2026-12-26 | Scan Context（baseline，20×60，80 m，ring key top-10） | — | 0.898 | 0.930 | 0.908 | 同向 0.993、**反向 0.617**（n=366）；跨 session（KAIST02→KAIST01/03）0.942 |
| 1 | 2026-12-27 | ResNet18 + GeM + FC256，batch-hard，PK 16×4，30 epoch（`runs/first_model`，best = epoch 24） | base.yaml | 0.832 | 0.946 | 0.857 | 同向 0.985、**反向 0.380**；跨 session 0.916。放寬到 15 m 時反向 0.719 > SC 0.664 |
| 2 | 2026-12-27 | label 5 / 10 m + 成對 hard negative 20–35 m（`runs/exp2_precise`，best = epoch 25） | exp2_precise.yaml | 0.874 | 0.950 | 0.897 | 同向 0.996、**反向 0.511**；跨 session 0.936。後 10 epoch 平均：全部 0.859、反向 0.457（實驗 1：0.815 / 0.315） |
| 2b | 2026-12-27 | 實驗 2，`pair_dist` 改成 10–20 m（`runs/exp2b_pair10`，best = epoch 29） | exp2b_pair10.yaml | 0.889 | 0.952 | 0.921 | 同向 0.999、**反向 0.563**；跨 session 0.945。後 10 epoch 平均：全部 0.877、反向 0.513。R@1%、F1max 已贏 SC |
| 3 | 2026-12-28 | 實驗 2b + 隨機旋轉增強（`runs/exp3_rotate`，best = epoch 21） | exp3_rotate.yaml | **0.925** | 0.984 | 0.923 | 同向 0.997、**反向 0.705**（SC 0.617）；跨 session 0.961（反向 0.659，SC 0.729）。後 10 epoch 平均：全部 0.911、反向 0.647。**第一次全面贏 SC** |
| 4 | 2026-12-28 | 實驗 3 + cosine 學習率（`runs/exp4_cosine`，**用 last = epoch 30**） | exp4_cosine.yaml | **0.923** | 0.989 | 0.923 | 同向 0.998、**反向 0.697**；跨 session 0.959（反向 0.589，SC 0.729）。後 10 epoch 平均：全部 0.919 ± 0.002、反向 0.682 ± 0.010（實驗 3：0.647 ± 0.030） |

Val = **KAIST02 單序列**（協定同 DCC01 測試；1492 個回訪，反向 366）。原本的 KAIST03 跨 session 驗證集太簡單（SC 0.995、未訓練模型 0.967），已棄用。實驗分析見 [docs/stage4_experiments.md](docs/stage4_experiments.md)。

## 最終測試（DCC，只跑一次）

2026-12-28 跑過一次，用實驗 4 的 `last.pt`（`runs/exp4_cosine/test_DCC01/`）。**之後不能再拿 DCC01 調任何東西。**

| 方法 | 全部 R@1 | 同向 | 反向 | R@1% | F1max | 用 KAIST02 門檻時 precision / recall |
|---|---|---|---|---|---|---|
| **Scan Context** | **0.866** | **0.983** | **0.381** | 0.911 | **0.872** | 0.865 / **0.817** |
| 實驗 4（旋轉 + cosine） | 0.834 | 0.977 | 0.256 | **0.939** | 0.857 | **0.868** / 0.799 |

**模型在 DCC01 輸給 SC。** 驗證集上贏（0.923 vs 0.898），測試集上輸（0.834 vs 0.866）：驗證集 KAIST02 是**訓練看過的地點**，DCC 是沒看過的地點。分析見 [docs/stage4_experiments.md](docs/stage4_experiments.md)。
跨 session（DCC02→DCC01）：還沒下載 DCC02。

## Scan Context baseline：DCC01 單序列（2026-12-26）

正式 baseline = ring key top-10。下面另外兩列是診斷用，不是拿 DCC 挑參數。
協定、指標定義、反向回訪分析、C++ 修正：見 [docs/stage2_eval_baseline.md](docs/stage2_eval_baseline.md)。

| 設定 | 子集 | n | R@1 | R@1% | F1max |
|---|---|---|---|---|---|
| **ring key top-10（baseline）** | 全部 | 1148 | **0.866** | 0.911 | 0.872 |
| | 同向 | 919 | 0.983 | 0.991 | 0.968 |
| | **反向** | 223 | **0.381** | 0.578 | 0.203 |
| ring key top-50 | 同向 / 反向 | | 0.995 / 0.538 | 0.999 / 0.691 | 0.969 / 0.253 |
| brute force | 同向 / 反向 | | 0.997 / 0.511 | 0.999 / 0.789 | 0.968 / 0.245 |

## 總結

