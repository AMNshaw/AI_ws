# 學習式迴環偵測：從這裡開始看

**一句話：** 拿現成的 BEVPlace++ 用我們的資料微調，在沒訓練過的地點，對向車道的回訪前 5 名找得到的比例從 0.426 升到 **0.937**。下一步是接進 C++ 的 SLAM。

**為什麼做這個：** 車子回到走過的地方時，SLAM 要認得出來（迴環），才能修正累積的漂移。同方向回來很好認。**反方向回來很難**，因為人在對向車道，看到的是建築的另一側。

---

## 走過的路線

綠色 = 有效，紅色 = 沒用或失敗，黃色 = 改變方向的轉折，藍色 = 還沒做。

```mermaid
flowchart TB
    D["第 1 階段：資料<br/>點雲轉成鳥瞰圖、用真值做標籤"]
    S["第 2 階段：先做評分和 baseline<br/>Scan Context：DCC01 反向 R@1 0.381"]
    BUG["順便抓到 SLAM 裡<br/>Scan Context 的 C++ bug"]
    E1["實驗 1：第一個模型<br/>KAIST02 反向 0.380，輸 SC 的 0.617"]
    E2["實驗 2、2b：標籤對齊評分、挑難的負樣本<br/>KAIST02 反向 0.563"]
    E3["實驗 3：隨機旋轉<br/>KAIST02 反向 0.705，第一次贏 SC"]
    E4["實驗 4：cosine 學習率<br/>分數穩定，KAIST02 反向 0.697"]
    T{{"換到沒看過的 DCC01：輸了<br/>反向 0.256，SC 0.381"}}
    E5["實驗 5：看遠一點 ±80 m<br/>沒有幫助"]
    E6{{"實驗 6：模型在記地點<br/>訓練過 0.807，沒訓練過 0.192"}}
    E7["實驗 7：模型找候選，SC 挑答案<br/>DCC01 反向 0.578"]
    E8["實驗 8：GICP 檢查前 5 名<br/>DCC01 反向迴圈 2.7% → 75.3%"]
    E9["實驗 9：純 SC 版放進真的 SLAM<br/>反向迴圈 0 → 17 個，全對"]
    R["比較公開模型<br/>BEVPlace++ 沒訓練就追平實驗 4"]
    E10["實驗 10：微調 BEVPlace++<br/>DCC01 反向 R@5 0.426 → 0.937"]
    O["匯出 ONNX<br/>輸出和 PyTorch 一致"]
    G["用 BEVPlace++ 猜 GICP 的起點<br/>DCC01 反向 89.2% → 100%"]
    N["下一步：接進 C++ SLAM"]
    F["最後：DCC02 只測一次"]

    D --> S --> E1 --> E2 --> E3 --> E4 --> T
    S --> BUG
    T --> E5
    T --> E6
    T --> E7 --> E8 --> E9
    E6 --> R --> E10
    E10 --> O --> N
    E10 --> G --> N
    BUG --> E9 --> N --> F

    classDef good fill:#d3f2dc,stroke:#2b8a3e,color:#1b1b1b
    classDef bad fill:#ffd9d9,stroke:#c92a2a,color:#1b1b1b
    classDef turn fill:#ffefb8,stroke:#b07d00,color:#1b1b1b
    classDef todo fill:#d6e6ff,stroke:#1c5fb8,color:#1b1b1b
    classDef base fill:#ececec,stroke:#666666,color:#1b1b1b
    class E3,E4,E7,E8,E9,E10,O,G good
    class E5 bad
    class T,E6,BUG turn
    class N,F todo
    class D,S,E1,E2,R base
```

實驗 2、2b 是灰色，因為它們在 KAIST02 變好，在沒看過的 DCC01 卻變差。

## 成績怎麼變的

DCC01（沒訓練過的地點）反向 R@1，也就是第 1 名就找對的比例：

| 方法 | 反向 R@1 |
|---|---|
| Scan Context（原本的 baseline，10 個候選） | 0.381 |
| Scan Context（25 個候選） | 0.466 |
| 實驗 1 → 2b → 3 → 4 | 0.152 → 0.072 → 0.215 → 0.256 |
| 實驗 4 找候選 + SC 挑答案 | 0.578 |
| BEVPlace++ 只用原作者的權重 | 0.287 |
| **BEVPlace++ 微調後** | **0.700** |
| BEVPlace++ 微調後 + SC | 0.726 |

SLAM 會用 GICP 檢查前 5 名，所以更重要的是 R@5：微調後 **0.937**。同方向在這些新方法都超過 0.99，不是問題。

## 五個最重要的教訓

1. **驗證地點一定要沒看過。** 只看 KAIST02，會把「記住這條路」當成「學會認路」。
2. **先有評分工具，再碰模型。** 評分工具還先抓到了 SLAM 的 bug。
3. **先懷疑，再量。** 盲區、看不夠遠都是很合理的猜測，量完都不是原因。
4. **訓練和評分的標準要一致。** 評分要 5 m 內，標籤就不能把 10 m 當成同一個地方。
5. **離線重寫的程式不等於真的程式。** 參數一樣，座標系不同，結果就不同（實驗 9）。

---

## 看哪一份

| 想知道 | 看這裡 |
|---|---|
| 點雲檔長怎樣、座標和時間的坑 | [stage1_data_pipeline.md](stage1_data_pipeline.md) |
| 分數怎麼算、Scan Context 怎麼運作、反向為什麼難 | [stage2_eval_baseline.md](stage2_eval_baseline.md) |
| 模型架構、一步訓練在做什麼、第一次訓練 | [stage3_first_model.md](stage3_first_model.md) |
| 每個實驗的問題、結果、學到什麼 | [stage4_experiments.md](stage4_experiments.md) |
| 所有數字的總表 | [../experiments.md](../experiments.md) |
| 最初的計畫 | [../ROADMAP.md](../ROADMAP.md) |

第一次看：先看這頁，再照 1 → 4 的順序。只有一點時間就看這頁加第 4 份。

2026-12-31 精簡過。要看當時的完整筆記：`git show 6860ed5:practice/04_learned_lc/docs/stage4_experiments.md`（換檔名就能看其他份）。

## 名詞

| 名詞 | 意思 |
|---|---|
| 反向回訪 | 從對向車道回到同一個地方 |
| keyframe | 每走 1.5 m 才留一幀 |
| BEV | 鳥瞰圖，從正上方看點雲 |
| 描述子 | 一張圖壓成一串數字。兩串越近，地點越像 |
| R@1 / R@5 | 第 1 名 / 前 5 名裡有找對的比例 |
| F1max | 還要決定「接不接受」時的綜合分數 |
| Scan Context（SC） | 不用學習的傳統描述子，我們的對手 |
| GICP | 把兩片點雲精確對齊，也用來檢查迴圈是真是假 |
| 內點比例 | 對齊後，0.5 m 內找得到對應點的比例 |
| ATE | SLAM 軌跡和真值的平均差距 |

## 資料怎麼分

| 用途 | 序列 | 說明 |
|---|---|---|
| 訓練 | KAIST01、KAIST03、Riverside01 | |
| 驗證 A | KAIST02 | 訓練時看過同一個地點，分數偏樂觀 |
| 驗證 B | DCC01 | 沒訓練過的地點。看過很多次，只算開發集 |
| **最後測試** | **DCC02** | **從沒跑過分數，方法定案後只跑一次** |
| 沒用到 | DCC03 | 和 DCC01 路線重疊 79%，拿來訓練會弄髒驗證 B |
