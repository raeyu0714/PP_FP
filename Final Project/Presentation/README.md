# Stencil3D 團隊期末報告

[Stencil3D.pptx](Stencil3D.pptx) 共 17 頁，含逐頁備忘稿與資料來源。[Stencil3D-Talk.md](Stencil3D-Talk.md) 提供 15 分鐘講稿、換手時間及問答。

| 頁次 | 建議時間 | 主題 |
|---|---|---|
| 1–3 | 0:00–2:00 | 模型、七點模板與平行更新 |
| 4–5 | 2:00–4:10 | CPU 向量化、快取分塊與雙執行緒 |
| 6–7 | 4:10–6:20 | GPU 平面重用、分派策略與 54 題測試 |
| 8–9 | 6:20–8:10 | 顯存限制與 GPU-only 傳輸成本 |
| 10–17 | 8:10–15:00 | Hybrid 設計、五輪驗證及結論 |

## 程式與數據

- [CPU 版本 3d9ff17](https://github.com/yuhsuncheng5-tech/stencil3d/tree/3d9ff171b470b0e744957801ec2591e92e83543a) 提供 A01 單執行緒累進測試。
- [GPU 報告](https://github.com/yuhsuncheng5-tech/stencil3d/blob/7ab53f4d3a2091288dce31392558433c0be62e86/Final%20Project/Report.md) 使用 RTX 5090 上各配置的實測時間重建分派結果。
- [協同排程 3132386](https://github.com/raeyu0714/PP_FP/tree/31323865b03c7f99867433c3b0ca0cdc22839f6f) 固定上述 CPU、GPU 版本。在 PP_FP 根目錄依照 [GPU4 執行環境](https://github.com/raeyu0714/PP_FP/tree/999c895/benchmark/results/gpu4-repair-focus-20261219) 設定後，執行 `bash scripts/cooperation.sh focus` 可重測 30 筆。
- [Focus.csv](Focus.csv) 擷取正式實驗的 30 筆量測，trial 以 0 至 4 編號。tail2 是 GPU-only，fixed30 是固定 30%，steal 是動態分工。各組時間以 ready_ms 中位數除以 1000 換算成秒。每輪以同深度的 tail2 時間除以候選時間，再對五個比值取中位數。PCIe 傳輸量為雙向 bytes 加總後除以 2³⁰。

CPU、GPU 與協同測試的計時範圍不同，各自和同組基準比較。大型網格採 FP64 抽樣及跨模式共同位置比對。固定比例掃描的跨批補測未納入這 30 筆正式測量。
