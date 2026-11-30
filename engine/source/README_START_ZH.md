# R16 第二階段重現候選包（作者內部，尚未公開）
本版以 2026-11-26 第一階段定稿與 1,672 個實證表格格子的獨立稽核為基準。既有模型引擎沿用正式成功版本；新整合的 B1–B4 補證、可攜式 REES46 設定及最終驗收需在第三階段完整實跑。
**本包不是公開發布版。** 先閱讀 STAGE2_STATUS_ZH.md、source_contract/SOURCE_ROLE_REGISTER.csv 與 provenance/SOURCE_PROVENANCE_AND_RIGHTS.md。舊版 README 與驗收名稱僅供歷史參照，與本檔衝突時以本檔為準。

1. 驗證 CANDIDATE_PACKAGE_MANIFEST_SHA256.csv（逐檔 SHA-256），在空目錄解壓縮。
2. 本機使用 Python 3.13.6。執行 SETUP_REPRODUCE.bat，安裝 requirements-lock.txt 所列精確版本；不以自測代替正式環境驗證。
3. 複製 LOCAL_REPRO_BINDINGS.example.json 為 LOCAL_REPRO_BINDINGS.json，填入 13 個原始資料角色的本機路徑。原始資料 SHA 不改；REES46 可用附帶的 design/rees46/config.json，其遮蔽版 SHA 有獨立鎖定及來源收據。若資料版本不同，停止並報告，不能改 SHA 讓預檢通過。
4. 第三階段先執行 RUN_REPRODUCE.bat --selftest 與 RUN_REPRODUCE.bat --preflight-only。僅在作者核准第三階段完整運算後，執行 RUN_REPRODUCE.bat --config LOCAL_REPRO_BINDINGS.json --out <NEW_OUTPUT_ROOT>。
5. 正式入口禁止 resume 選項；新跑次從原始資料計算，74 個擬合必須新建，歷史結果只用於核對。B1–B4 由當次輸出補算，不取歷史結果作輸入。四張圖、1,672 格表格、補證指定數值分別驗收；顯示精度差異列 REVIEW，不代表科學結果失敗，保留原核准容忍度政策供作者裁決。
6. 回傳 DELIVERY 中的安全結果包及驗收收據；保留原始資料、逐事件輸出與本機綁定在本機。若失敗，保留日誌，先釐清工程根因，只修復必要支路，不自動重啟全市場運算。

注意：舊版獨立 X5 HGB 環境是可選歷史診斷，原始設定含本機路徑，仍不具完整原始設定位元組。主正式路徑用已成功的 x5_r16_config.json；其獨立歷史診斷不能冒充正式擬合。公開及匿名性/資料授權審查屬後續階段，尚未授權。封裝不含供應商原始資料，部分研究衍生資產仍需權利核對。
