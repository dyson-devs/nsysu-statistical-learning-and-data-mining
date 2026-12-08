# 台灣水果批發價格與氣象資料：清洗與 EDA

本專案完成資料下載、資料清洗與探索性資料分析（EDA），不包含預測模型、因果推論或正式的預警模型。研究期間為 **2016-01-01 至 2025-12-31**；所有原始資料都可免 API Key 重建。

## 研究範圍與明確目標

核心研究對象是四種國產水果，另加入一種進口水果作為負對照：

| 作物代號 | 品項 | 研究角色 | 代表產區氣象站 |
|---|---|---|---|
| A1 | 香蕉 | 高產量、全年交易，適合觀察颱風與豪雨後的供給衝擊 | 高樹、旗山、竹山 |
| P1 | 番石榴－珍珠芭 | 全年供應且主產區集中 | 旗山、田尾 |
| I1 | 木瓜－網室紅肉 | 對風雨與設施受損可能較敏感 | 高樹、左鎮 |
| R1 | 芒果－愛文 | 季節性強，適合區分正常旺淡季與異常價格 | 左鎮（鄰近臺南芒果產區） |
| X69 | 蘋果－富士進口 | 負對照；理論上不應直接受台灣產區天氣影響 | 不配對本地產區氣象 |

市場固定為台北二（104）、台北一（109）、三重區（241）、台中市（400）與高雄市（800）。主要研究量是每日平均批發價（元／公斤）與交易量（公斤）。

EDA 回答下列問題：

1. 各水果的價格、交易量、季節性與跨市場差異長什麼樣？
2. 哪些日期出現相對於該水果／市場自身歷史的劇烈價格波動？
3. 價格與交易量是否呈現穩定的描述性關聯？
4. 代表產區的溫度、濕度、風速與降雨資料品質如何，是否適合下一階段研究？
5. 國產水果與進口富士蘋果的季節型態、波動程度是否不同？

「代表站」只是可重現且有長期資料的產區代理，不等於每一批貨的實際產地。本 notebook 的天氣—價格關聯只做描述，不宣稱因果。

## 資料來源

### 1. 農產品批發市場交易行情

- 資料提供者：農業部資料開放平臺
- 資料集：[農產品交易行情](https://data.gov.tw/dataset/8066)
- 官方 API 說明：[農產品交易行情 API](https://data.moa.gov.tw/open_detail.aspx?id=037)
- 端點：`https://data.moa.gov.tw/Service/OpenData/FromM/FarmTransData.aspx`
- 主要欄位：交易日期、作物代號、作物名稱、市場代號、市場名稱、上價、中價、下價、平均價、交易量
- 注意：API 的 `Crop` 參數是名稱模糊查詢，所以 raw 檔可能含相近品項；清洗時再依 `作物代號` 精確篩選。

### 2. 氣象署測站資料

- 官方來源：[CODiS 氣候觀測資料查詢服務](https://codis.cwa.gov.tw/StationData)
- 官方測站清單 API：`https://codis.cwa.gov.tw/api/station_list`
- 逐日歷史 CSV：[Raingel/historical_weather](https://github.com/Raingel/historical_weather)
- 說明：逐日 CSV 是依 CODiS／中央氣象署資料整理的免金鑰鏡像；測站名稱、座標、起訖日則在下載時以官方測站清單再次核對。
- 使用欄位：日均溫、日最高溫、日最低溫、相對濕度、平均風速、最大陣風、日降雨量。

## 專案結構

```text
fruit_price_eda/
├─ fruit_price_eda.ipynb       # 清洗與完整 EDA
├─ README.md
├─ requirements.txt
├─ scripts/
│  └─ download_data.py         # 可重現的免金鑰下載程式
├─ data/
│  ├─ raw/agri/                # 農業部 API 原始 JSON
│  ├─ raw/weather/             # 氣象逐日 CSV 與官方測站 metadata
│  └─ processed/               # notebook 輸出的清理資料
└─ outputs/figures/             # notebook 輸出的 EDA 圖
```

## 執行方式

PowerShell：

```powershell
cd fruit_price_eda
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts\download_data.py
jupyter lab fruit_price_eda.ipynb
```

若 raw 資料已存在，下載程式會略過；要重新抓取可加 `--force`。Notebook 可以從頭執行，會輸出：

- `data/processed/fruit_market_daily_clean.csv`
- `data/processed/weather_daily_clean.csv`
- `data/processed/fruit_weather_daily_eda.csv`
- `data/processed/extreme_price_days.csv`
- `outputs/figures/*.png`

## 清洗原則

- 民國日期轉為 ISO 西元日期。
- 作物與市場均依代號精確篩選，避免名稱模糊查詢造成污染。
- 價格與交易量轉成數值；非正價格與負交易量視為缺值。
- 移除完全重複列；若同一日／作物／市場仍重複，價格以交易量加權、交易量加總。
- 不用前後值補齊休市日或未交易日，避免製造不存在的交易。
- 氣象特殊缺值符號轉為 `NaN`；微量雨 `T` 轉為 0 mm。
- 劇烈波動同時要求 28 筆滾動中位數／MAD 的 `|robust z| ≥ 3.5`，且相較前一交易日變動至少 20%；這是降低連續誤報的 EDA 旗標，不是預警模型。

## 解讀限制

- 市場交易資料沒有逐批產地，代表站只是產區層級代理。
- 缺少的交易日期可能是休市、沒有成交或資料缺漏，不能一律視為零。
- 只看同日或簡單彙整關聯無法證明氣象造成價格變化。
- 芒果有強烈季節性；應在同月份或產季背景下解讀極端值。
- 富士進口蘋果受匯率、航運、進口來源國供給等因素影響，本專案未納入這些外部資料。
