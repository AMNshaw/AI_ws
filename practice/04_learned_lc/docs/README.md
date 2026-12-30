# 階段筆記

每個階段一份，內容是結果、判斷依據和討論過的重點，精簡過。原始數字的總表在 [`../experiments.md`](../experiments.md)，計畫在 [`../ROADMAP.md`](../ROADMAP.md)。

| 階段 | 筆記 | 狀態 |
|---|---|---|
| 0 環境 | —（venv：`~/AI_ws/venv_dl`，cu121） | 完成 |
| 1 資料管線 | [stage1_data_pipeline.md](stage1_data_pipeline.md) | 完成；DCC01、KAIST01/02/03、Riverside01 已快取 |
| 2 評估與 baseline | [stage2_eval_baseline.md](stage2_eval_baseline.md) | 完成；SC DCC01 R@1 0.866（反向 0.381） |
| 3 第一個模型 | [stage3_first_model.md](stage3_first_model.md) | 完成：第一個模型 Val R@1 0.832（反向 0.380） |
| 4 實驗迭代 | [stage4_experiments.md](stage4_experiments.md) | 第一輪完成：驗證集（看過的地點）贏 SC，**DCC01 測試輸 SC**（0.834 vs 0.866，反向 0.256 vs 0.381）；DCC01 改成驗證 B（沒看過的地點），新測試集 DCC02 已備妥、沒跑過分數；實驗 5 / 5b（BEV ±80 m）沒有改善；實驗 6：反向的瓶頸是訓練地點太少；**實驗 7：模型 + SC 兩步檢索在 DCC01 贏 SC**（0.916 vs 0.888，反向 0.578 vs 0.466）；**實驗 8：GICP 檢查前 5 名、改用內點比例，DCC01 反向迴圈從 2.7% 到 75.3%**；實驗 9：純 SC 版已放進 `lio_slam_shaw`，重播反向 63%、零錯誤，順便修掉兩個座標 bug；公開模型比較：BEVPlace++（KITTI 權重）跟實驗 4 打平；**實驗 10：微調後 DCC01 反向 R@5 0.426 → 0.937，目前最好的模型**，下一步接進 C++ |
| 5 接回 SLAM | `stage5_slam_integration.md`（之後新增） | 選做 |

每份筆記的格式：摘要（產出、結論、待辦）→ 細節（每個判斷都附量測依據）→ 怎麼重現。
