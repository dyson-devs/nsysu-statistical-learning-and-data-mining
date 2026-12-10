# 台灣水果批發市場價格氣象預測系統 (2016–2025)

本專案建立一套**模組化、可重現、嚴格防止資料洩漏 (Data Leakage)** 的機器學習與時間序列預測管線，整合農業部（MOA）批發市場逐日交易行情與中央氣象署（CWA）產區測站逐日氣象觀測，針對台灣五大批發市場的四種國產水果進行多視界 ($h \in \{1, 3, 7, 14\}$ 實際交易日) 價格與 80% 預測區間預測，並以進口富士蘋果 (`X69`) 作為負對照組（Negative Control）驗證氣象特徵的真實因果預測增益。

---

## 一、核心設計原則與領域約束

1. **研究期間與嚴格時間切分**：
   - 研究區間：`2016-01-01` 至 `2025-12-31`（民國 105 年至 114 年）。
   - 訓練集 (Train)：`2016–2022`（7 年）
   - 驗證集 (Validation)：`2023`（1 年，用於 Early Stopping 與模型選擇）
   - 盲測集 (Hold-out Test)：`2024–2025`（2 年，完全獨立評估）
2. **嚴禁補造休市日**：
   - 台灣果菜批發市場逢週一及國定假日休市，**嚴禁**使用 `ffill` 或內插法偽造休市日紀錄；所有滯後特徵與預測視界 $h \in \{1, 3, 7, 14\}$ 皆嚴格基於「實際交易日序列」計算。
3. **氣象缺值原生保留**：
   - 微量雨 `'T'` 轉為 `0.0`，特殊缺值符號（`'X'`, `'...'`, `'--'`, `'/'`, `''`）轉為 `NaN`，保留測站長期缺值交由梯度提升樹模型（LightGBM / XGBoost / CatBoost）原生處理。
4. **負對照組安慰劑檢定 (`X69`)**：
   - 進口富士蘋果 (`X69`) 預設不配對台灣產區氣象站 (`CROP_STATIONS['X69'] = []`)，並在評估階段強制為 `X69` 掛載台灣南部果樹產區氣象站（高樹/旗山/左鎮）訓練 Tier 2 安慰劑模型，驗證其誤差改善無統計顯著或遠低於國產水果。

---

## 二、研究標的與產區氣象站對照

- **國產目標作物**：
  - `A1` 香蕉：高樹 (`C0R470`)、旗山 (`C0V740`)、竹山 (`C0I110`)
  - `P1` 珍珠芭樂：旗山 (`C0V740`)、田尾 (`C0G820`)
  - `I1` 網室紅肉木瓜：高樹 (`C0R470`)、左鎮 (`C0X200`)
  - `R1` 愛文芒果（季節性產）：左鎮 (`C0X200`)
- **負對照組**：
  - `X69` 進口富士蘋果：無產區測站 (`[]`)
- **批發市場**：台北二 (`104`)、台北一 (`109`)、三重區 (`241`)、台中市 (`400`)、高雄市 (`800`) 及全台五大市場交易量加權均價 (`ALL`)。

---

## 三、專案目錄結構

```text
fruit_price_forecast/
├── configs/
│   └── config.yaml                 # 作物、市場、測站對照、切分年份與超參數設定
├── data/
│   ├── raw/                        # 原始農業部 JSON 與氣象署 CSV 資料
│   ├── processed/                  # 清洗後主表與監督式學習特徵寬表 (.parquet)
│   └── predictions/                # 2024–2025 測試集逐日預測與 80% 預測區間明細
├── src/
│   ├── config_loader.py            # YAML 設定讀取與驗證
│   ├── data/
│   │   ├── clean_market.py         # 民國年轉西元年、精確代號篩選、交易量加權彙整
│   │   ├── clean_weather.py        # 特殊符號清洗、物理極值過濾、站點合併
│   │   └── dataset_builder.py      # 交易日與產區氣象對齊、建構多步預測目標 y_{t+h}
│   ├── features/
│   │   ├── price_features.py       # 歷史價量 Lag、滾動中位數/MAD/Z-score、跨市場價差
│   │   ├── calendar_features.py    # 國曆週期傅立葉編碼、台灣五大農曆節慶距離特徵
│   │   └── weather_features.py     # 短期(1-7日)、中期(14-30日)、長期(31-90日)氣象滯後特徵
│   ├── models/
│   │   ├── baselines.py            # Tier 0: Persistence 基準與去年同期季節基準
│   │   ├── tree_models.py          # LightGBM / XGBoost / CatBoost 封裝與分位數回歸
│   │   └── trainer.py              # 時間切分、Expanding Window CV 與三組消融訓練器
│   └── evaluation/
│       ├── metrics.py              # MAE/RMSE/MAPE/sMAPE/R2/PICP、DM 檢定與 X69 負對照檢定
│       ├── explainability.py       # SHAP 特徵重要度與氣象滯後期貢獻拆解
│       └── plotting.py             # 繁體中文消融對比圖、SHAP Top-15 圖與預測區間走勢圖
├── scripts/
│   ├── 00_download_data.py         # 執行農業資料及天氣資料下載
│   ├── 01_prepare_data.py          # 執行資料清洗與多步目標建構
│   ├── 02_build_features.py        # 生成監督式學習特徵寬表
│   ├── 03_train_and_evaluate.py    # 執行消融實驗、DM 檢定與 X69 負對照檢定
│   └── 04_generate_report.py       # 生成 SHAP 圖表、走勢圖與 outputs/REPORT.md
├── tests/
│   ├── test_data_pipeline.py       # 驗證民國年轉換、加權均價與不補造休市日
│   └── test_no_leakage.py          # 竄改 t+1 未來資訊驗證 t 日特徵 100% 不變
├── outputs/
│   ├── figures/                    # 高解析度 PNG 實驗圖表
│   ├── metrics/                    # 消融評估指標、DM 檢定、SHAP 與負對照 CSV
│   ├── models/                     # 已訓練最佳模型與分位數模型權重 (.joblib)
│   └── REPORT.md                   # 自動化繁體中文實驗總結報告
└── requirements.txt
```

---

## 四、環境安裝與完整執行指令

### 1. 安裝相依套件
建議使用 Python 3.10 或以上版本：

```bash
pip install -r requirements.txt
```

### 2. 依序執行完整管線（步驟 00 至 04 與單元測試）

```bash
# 步驟 0：下載農業部交易行情與氣象署測站資料
python scripts/00_download_data.py

# 步驟 1：清洗農業部交易行情與氣象署測站資料，建立多步預測資料集
python scripts/01_prepare_data.py

# 步驟 2：建構歷史價量、台灣農曆節慶與多尺度農業氣象特徵寬表
python scripts/02_build_features.py

# 步驟 3：執行防資料洩漏與資料管線單元測試
pytest tests/ -v

# 步驟 4：執行 Expanding Window CV、三組消融實驗、DM 統計檢定與 X69 負對照檢定
python scripts/03_train_and_evaluate.py

# 步驟 5：執行 SHAP 可解釋性分析、生成圖表並輸出 outputs/REPORT.md
python scripts/04_generate_report.py
```

---

## 五、主要輸出產物一覽

- `outputs/metrics/ablation_summary_by_crop_horizon.csv`：各作物與預測視界之 Tier 0 / Tier 1 / Tier 2 平均評估指標
- `outputs/metrics/dm_test_results.csv`：Diebold-Mariano 統計顯著性檢定結果 ($p$-value 與統計量)
- `outputs/metrics/negative_control_check.csv`：`X69` 進口富士蘋果掛載台灣氣象站之安慰劑驗證結果
- `outputs/metrics/shap_feature_importance.csv` & `shap_weather_lag_contributions.csv`：SHAP 特徵重要度與氣象滯後窗口貢獻度
- `outputs/figures/*.png`：消融實驗誤差對比圖、SHAP Top-15 長條圖與 2024–2025 實際價格 vs 80% 預測區間走勢圖
- `outputs/REPORT.md`：完整繁體中文實驗總結報告
