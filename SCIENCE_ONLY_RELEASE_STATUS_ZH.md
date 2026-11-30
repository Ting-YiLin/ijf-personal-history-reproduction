# R20.5 科學重現候選狀態

- Grocery 交易／商品原表等價，促銷只核對 SHA-256；固定設計不隨包提供，由本機綁定檔提供。
- Grocery 事件與特徵由 pyreadr 和 MIT rdata 兩路產生相同摘要。
- Grocery 固定設計使用授權本機路徑和鎖定 SHA；H&M 同跑次直接從新建事件調參，不讀舊產品組 crosswalk 或 2700-cell lambda crosswalk。
- 同跑次 R15 擬合 checkpoint 只在來源、特徵、程式與環境簽章相同時重用；`--resume-from` 僅接受同一跑次。
- 合成／負向驗收和鎖定環境檢查通過。
- 本候選未從供應商 RAW 執行到現行稿所有表圖的完整端到端流程；不代表完整公開重現通過。
- 原始資料、私人映射、事件列、模型物件及 worker logs 均不包含。
