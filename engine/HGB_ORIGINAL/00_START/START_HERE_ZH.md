# IJF（國際預測期刊）X5 原始 HGB（梯度提升模型）一次性重建

## 本輪唯一科學問題

2026年10月的凍結 HGB 原設定是否能夠在 SHA-256（來源雜湊）鎖定的 X5 交易資料與事前商品映射上，**重新擬合**並重現正式測試損失：近期市場 `0.8373784882693532`、累積市場 `0.8657506980484097`（NLL，負對數損失）？

**本輪不尋找最佳參數，不重訓 V11（第十一輪）新候選，不分析其他市場、不修改 R14（第十四版）稿件。** 不再尋找已遺失的10月模型序列化物件。重建成功＝新模型在相同原設定下的彙總預測數值吻合；不等於找回當年已擬合模型身份。

## 操作順序

1. 原樣解包，先閱讀 `00_START/START_HERE_ZH.md`、`00_START/EXECUTION_AND_RETURN.md`、`00_START/SCIENCE_ACCEPTANCE.md`。
2. 檢查 `%USERPROFILE%\MRSP_EXT\RAW\C_X5\retailhero-uplift.zip`、`%USERPROFILE%\MRSP_EXT\BINDINGS_PREOUTCOME\C_TASK_MAPPING_PREOUTCOME.json` 是否存在且雜湊吻合。若位置不同，只能用環境變數指定替代**同一雜湊**之來源。
3. 使用 Python 3.13及原 `RUNTIME_WHEELS.json`（環境鎖）所宣告的套件版本；若不一致請先找原 `RUNTIME/LOCAL_PY`，或由 Codex（程式代理）在隔離環境安裝並驗證 wheel（套件檔）SHA。**禁止直接執行原 bootstrap_runtime.py（啟動器）或 final_controller.py（總控）**，因為其預設會同時跑另一個市場。
4. 如缺正確環境，可先執行 `SETUP_ONLY_LOCKED_RUNTIME.bat`，僅建立隔離 Python（程式語言）環境並下載已核對 SHA 的原套件；**不會執行研究模型**。
5. 執行 `RUN_PACKAGE_SELFTEST.bat`（離線工作包自測）及 `RUN_SOURCE_PREFLIGHT.bat`（完整來源預檢）。預檢不會擬合模型。
6. 僅在前置全部通過後，執行 `RUN_ORIGINAL_X5_REFIT_ONCE.bat`。若因來源或環境失敗，記錄阻擋，不偷偷改用其他設定。
7. 重擬合新模型後，程式先寫 `FRESH_RESULT_LOCK_BEFORE_COMPARE.json`，之後才讀取原始 HGB 歷史數值進行核對。
8. 若匹配，回傳 `RETURN_SAFE_REVIEW`（可分享彙總）內的結果及原始來源核對收據；若不匹配，回傳 BLOCKED（阻擋）及差異，禁止自動調參或再次訓練。
9. 用 `EXPORT_SAFE_RETURN.bat` 輸出安全 ZIP（壓縮檔），**不要上傳整個 PRIVATE 執行目錄，原始資料、快取、擬合模型、家戶／事件列均不得打包**。

## 成功／失敗身份

- `PASS_FRESH_REFIT_AGGREGATES_MATCH_HISTORICAL`：指定來源、程式、設定、宣告環境均相符；新擬合結果在既定容差內重現歷史平均損失。無法推論當年原始模型物件完全相同。
- `BLOCKED_FRESH_REFIT_NUMERICAL_MISMATCH`：同原設定新模型無法重現既有結果，停止，不更改歷史基準。
- 其他 `BLOCKED_*`：來源、環境、資料身份或工程阻擋，不能當作市場／模型的科學反證。

最終決策：只向研究主控回報，是否修改論文與是否保留 HGB 為另一項獨立裁決。
