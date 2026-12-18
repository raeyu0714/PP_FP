# CPU/GPU 工作分配實驗

只改 benchmark。CPU 3d9ff17、GPU 7ab53f4、求解器與 kernel 均保留。從 PP_FP 根目錄在 Slurm 提交節點執行，沿用 team_research.sh 的 CUDA 13.3、SM120、96 GiB 主記憶體及 NumPy 環境。若 NumPy 安裝在原本的自訂目錄，先執行下列第一行。

```bash
export PYTHONPATH="$HOME/pp-fp-runs/numpy-site:${PYTHONPATH:-}"
export RESEARCH_NODE=gpu4
python3 tests/test_cooperation.py
bash scripts/cooperation.sh plan pilot
bash scripts/cooperation.sh pilot
```

plan 只列 JSON。pilot 有 15 個量測工作，另有一次建置與 CTest。確認輸出為 PASS 15 / 15，再開始正式比較。

```bash
bash scripts/cooperation.sh main
```

main 先跑 ratio，全部通過後沿用同一 binary 執行 confirm。兩階段分別印出 Results 目錄。已完成 ratio 時可直接指定其結果目錄。

```bash
bash scripts/cooperation.sh confirm --source results/REPLACE_WITH_RATIO_DIRECTORY
```

## 測試矩陣

各列也能單獨執行，例 `bash scripts/cooperation.sh cap`。預設 2 核、12 步、T=2、顯存預算 32,598,130,688 bytes，溢出時分配單位為 16 層 Z。這是主機排程區塊，GPU 內部策略由原實作決定。一般組比較 tail2、fixed30、steal、guided、feedback。

|指令|量測數|用途|
|---|---:|---|
|pilot|15|64 GiB 寬網格，正常 12 步、正常 32 步、限制 8 GiB 的 12 步|
|ratio|45|34、48、64 GiB，固定比例 0 至 100% 每 10%，另加 tail2 和三種動態策略|
|confirm|90–105|上述三個尺寸，每組另加單搬運執行緒 tail 和預先選定的固定比例，與 fixed30 重合時去重，每項五次|
|size|31|固定 XY 為 1024²，2、16、28 GiB 比 resident 和 resident-hybrid16，32、34、40、48、64 GiB 比一般組|
|cap|30|64 GiB，1024×1024×4096，軟體限制 4、8、12、16、24、30 GiB。固定幾何使 4 GiB 仍能分配 16 層|
|steps|30|64 GiB 寬網格，2、4、12、20、32、64 步|
|depth|20|34、64 GiB，呼叫既有 T=1 與 T=2 路徑，獨立分析|
|cores|20|64 GiB 寬網格，2、4、8、16 核。需有相應配額。tail2 固定使用兩個搬運執行緒，Hybrid 使用其餘核做計算|
|large|5|80 GiB，預設申請 128G 主記憶體，需確認配額|

寬網格為 1024×2048×2048。ratio 和 confirm 在 34、48 GiB 採 1024² 截面，64 GiB 使用寬網格。要單獨討論尺寸效應請使用 size。固定比例套用於可分配的溢出區塊，最後接縫由 GPU 負責。fixed0 走相同排程路徑但 CPU 不計算。tail2 是兩個主機執行緒搬運、全部格點由 GPU 計算的主要對照。feedback 是既有回饋策略，team-auto 不參加本次比較。

## 評量及重現

- 除 confirm 外預設為單次探索。ratio 固定一次。其他組可加 `--trials 5` 正式重測，例如 `bash scripts/cooperation.sh cap --trials 5`。五次時每次獨立配置先跑一次同尺寸同模式預熱，再以另一個程序計時，保留 warmup.log，預熱不列入中位數。每輪輪替方法順序。
- 選擇階段取固定比例中 READY_MS 最短者，記錄來源 summary.csv 的 SHA-256，確認階段重新測量。這是有限候選的估計值，不能視為理論最佳。五次確認耗時較長，共 90–105 次預熱及同數量計分程序。
- 每項先做 odd/even 小網格全域 FP64 與固定邊界檢查，結果在 full_fp64.json。另做 3/4 步抽樣與 GPU 對照。大案例 20 步內採 FP64 抽樣，超過 20 步只檢查有限值、固定邊界抽樣和跨模式共同位置。不同 cap 使用不同接縫，分開比較。
- cooperation.csv 含 READY_MS 中位數、最小最大值、逐輪 GPU 時間除以候選時間的中位數、大於 1 的次數、雙向 PCIe GiB 中位數。median_gap_pct 為逐輪 (候選時間 / 選定固定比例時間 − 1) × 100 的中位數，負值較快。缺資料時標 INCOMPLETE，不作該比較。
- summary.csv 保留實際 CPU 比例、吞吐量、setup、pack、CPU、H2D、kernel、D2H、commit、wait、gather 等原始資料。各階段可重疊，不能直接相加，也不能將 host wait 當作 GPU idle。READY_MS 從輸入已在主記憶體到輸出可用，不含輸入生成與驗證。
- 預設每程序逾時 900 秒，Slurm 每項上限 35 分鐘。可依分區設定 RESEARCH_TIMEOUT、RESEARCH_WALLTIME、TEAM_MEM。失敗先看 jobs.tsv、對應編號的 srun.log 和 solver.log。請保留整個結果目錄，含 plan.json、binary.sha256、revision.txt、upstream-pins.txt 和失敗紀錄。
