# R16 一鍵重現候選程式

這是一份作者本機候選包。正式計算只讀供應商 RAW 與已凍結的 REES46 路由設定；歷史結果只供計算完成後的驗證。X5 映射由原始生成器規則從 provider RAW 的 `products.csv` 重建，使用固定種子、群組排序、J 回退與序列化規則，且必須與歷史映射 SHA-256 完全一致。入口不需要封存映射 JSON。請勿將私人綁定檔、RAW、重建映射或行級輸出放入程式 ZIP 或公開資料庫。

## 啟動

1. 將 `LOCAL_REPRO_BINDINGS.example.json` 複製成 `LOCAL_REPRO_BINDINGS.json`，填入本機供應商 RAW 與 REES46 凍結設定位置。保留範例內預先鎖定的 SHA-256。無須綁定或提供 X5 封存映射。
2. Windows 首次執行 `SETUP_REPRODUCE.bat` 建立獨立 `.venv` 並安裝鎖定套件。`RUN_REPRODUCE.bat` 會先驗證 Python 3.13 與所有鎖定版本，缺漏時安裝後再驗證：

   ```powershell
   .\RUN_REPRODUCE.bat --preflight-only
   .\RUN_REPRODUCE.bat
   ```

3. 完整正式計算在 `output_root` 內建立唯一 run ID，依序完成四市場 RAW、原始調參、R15 邏輯擬合、統計、表圖與安全回傳包。單一市場失敗時會留下該市場收據並繼續其他支路。Grocery RDS/RDA 使用 MIT `rdata==1.1.0`；促銷原始檔僅做 SHA-256 驗證，不解碼。固定 99 組設計須由作者／編輯受控途徑合法取得，程式不重建或猜測設計。

RAM 有限時請將 `workers` 設為 `1`，以 `threads` 控制原生運算執行緒。完整四市場加 74 個邏輯擬合約需一小時上下；時間以實際資料與硬體為準，程式不會因預估時間降低科學設定。

## 恢復同一新跑次

只有在同一 run ID 的來源、上游輸出、程式與環境 hash 通過檢查時，才可用 `--resume-from`。不得把歷史答案、歷史特徵、舊 lambda 表、舊預測或逐事件損失當成新跑次輸入。

```powershell
python run_reproduce.py --config LOCAL_REPRO_BINDINGS.json --resume-from <SAME_RUN_ROOT>
```

恢復時不得另指定 `--out`。程式會比對來源鎖、Python、套件版本與 requirements 鎖；只接受同一跑次目錄。各市場模型檢查點會按其來源、特徵、程式與環境簽章重用，不匹配的項目才會重算。不要刪除或搬動跑次內檢查點。

## 驗收

```powershell
python run_reproduce.py --selftest
```

這會執行合成資料、負面來源鎖與模型 smoke 驗收；合成資料不替代正式市場結果。每次正式輸出同時留下 fresh 結果鎖、階段命令／耗時／退出碼、74 fits 邏輯／實際計數、逐項結果比較、claim trace、表格區塊狀態、四張重算圖、remaining blockers，以及通過 CRC、SHA-256 與敏感路徑掃描的安全 ZIP。

論文凍結，不編輯、不投稿、不公開。安全結果包不含供應商 RAW、映射、逐事件資料、預測陣列、模型快取、私人本機路徑或金鑰。
