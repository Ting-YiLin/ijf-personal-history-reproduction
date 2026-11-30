# Codex（程式代理）執行契約與私密資料安全

## Windows（視窗系統）最簡命令

在已安裝原鎖定套件的 Python 3.13 環境執行：

```bat
SETUP_ONLY_LOCKED_RUNTIME.bat
RUN_PACKAGE_SELFTEST.bat
RUN_SOURCE_PREFLIGHT.bat
RUN_ORIGINAL_X5_REFIT_ONCE.bat
EXPORT_SAFE_RETURN.bat
```

環境變數可指定其他位置，但必須是同 SHA-256（雜湊）來源：

```bat
set "X5_REFIT_RAW=C:\PRIVATE\retailhero-uplift.zip"
set "X5_REFIT_MAPPING=C:\PRIVATE\C_TASK_MAPPING_PREOUTCOME.json"
set "X5_REFIT_OUTPUT=C:\PRIVATE\IJF_X5_ORIGINAL_ONE_SHOT_RESULT"
```

在工作包原本 `01_FROZEN_SOURCE/CONTROL/RUNTIME_WHEELS.json` 所宣告的 Python 3.13、NumPy 2.5.3、scikit-learn 1.9.1 等完整鎖定環境運作。**原始10月3日實際載入版本沒有單獨收據**，所以這是復原宣告設定，不是歷史實際環境完全一致的證明。禁止為了繞過版本檢查，擅自修改凍結套件鎖、程序或驗收程式。不得執行原大型 C/Z 總控。

若既有 Python 環境不同，`SETUP_ONLY_LOCKED_RUNTIME.bat` 將驗證原輪檔 SHA、建立私人隔離環境，**只安裝套件，不執行模型**；安裝失敗即停止。若無法找到可用輪檔，回報 `BLOCKED_RUNTIME`，不要無證據地改成新版並稱為原始環境。

## 執行輸出與回傳

- `PRIVATE_DO_NOT_UPLOAD/X5_REBUILT_MAPPED_EVENTS.npz`：從原始交易重建之事件快取，**禁止回傳**。
- `PRIVATE_DO_NOT_UPLOAD/hgb_current.joblib`、`hgb_cumulative.joblib`：本輪新擬合的模型，非原 Oct3 物件，**禁止回傳**。
- `RETURN_SAFE_REVIEW/FRESH_RESULT_LOCK_BEFORE_COMPARE.json`：比較歷史答案前保存的新結果。
- `RETURN_SAFE_REVIEW/FINAL_REFIT_ACCEPTANCE.json`：已預設容差內是否吻合，含雙向差異及身份。
- `RETURN_SAFE_REVIEW/STOP_REASON.json`：失敗時供公開摘要；私人完整錯誤需由 Codex 在本機檢查。

最終只上傳由 `EXPORT_SAFE_RETURN.bat` 產生的 `IJF_X5_ORIGINAL_ONE_SHOT_RETURN_SAFE.zip` 及 SHA-256 sidecar（摘要附檔）。不得把安全 ZIP 當作公開發布的授權保證；只供研究主控閱覽。

## 工程限制

- 不新增、減少或重排任何 task（任務）及六個商品位置。
- 不根據歷史結果選種子、超參數或樣本；不進行「更接近歷史」的第二輪嘗試。
- 一旦私人輸出目錄已存在，腳本阻擋重跑；若需另一次執行，須研究主控明確授權。
- 失敗只能修復環境、路徑或設備權限，修復前後紀錄必須一致；不得自行更改科學程式與來源身份。
- 禁止上傳 RAW（供應商原始資料）、mapping（候選位置映射）、cache（事件快取）、模型物件、逐事件損失、私人絕對路徑或用戶／家戶識別。
