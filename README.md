# PrecogRail — 列車/設備歷史資料自動化故障預測模型

HackRail 鐵客松「概念創新組」徵件專案（主題一-4：列車/設備歷史資料自動化故障預測模型）。

以列車運行感測資料為基礎，建立「故障前兆偵測模型」，核心是**事前預警而非事後排除**：在設備真正故障前提前識別異常訊號，從大量感測數值中自動找出最能預警故障的訊號組合，並提供可解釋的風險排序，讓維修資源優先投入高風險車輛/設備。目標使用者為鐵道機構維修單位與行車調度中心。

完整企劃內容見 [HackRail_企劃書.md](HackRail_企劃書.md)。

## 目前實作狀態

徵件階段僅取得桃園捷運資料的欄位說明、尚無法取得實際資料，因此改用公開的 **MetroPT-3**（葡萄牙地鐵列車空壓機 APU 感測資料）作為代理資料集，完整跑過一遍企劃書設計的五層 pipeline，驗證方法論的可行性與限制，待通過初選簽 NDA 後再套用真實桃捷資料。

詳細發現、限制與對提案文件的寫作建議見 [docs/methodology_findings.md](docs/methodology_findings.md)；MetroPT-3 欄位與桃捷企劃書欄位的對照見 [docs/column_mapping.md](docs/column_mapping.md)。

**關鍵發現**：MetroPT-3 的 4 筆故障事件中，3 筆為「突發型」（故障前 1 小時內無可觀察徵兆）、1 筆為「漸進型」（故障前 10+ 小時即可觀察到壓力/電流/油溫緩步上升）。留一事件交叉驗證（LOEO）顯示：只有訓練集包含漸進型樣本時，模型才對其他事件有預測力（PR-AUC 提升至基準的 19–20 倍）；若漸進型事件本身被留出當測試集，模型完全學不到。這驗證了「4 筆故障事件不足以支撐穩健監督式分類器」這項已知限制，也帶出新洞見：故障前兆的可偵測性因故障成因（漸進劣化 vs. 突發損壞）而異。

## 系統架構（五層 pipeline）

1. **資料層**：列車感測資料（特徵）＋ 異常事件紀錄（標籤）
2. **資料清洗層**：時間戳對齊、缺值處理、感測雜訊過濾（IQR / z-score）
3. **特徵工程層**：滑動窗口統計量、交叉特徵、標籤對齊
4. **建模層**：異常偵測模型（無標籤 baseline）→ 監督式分類模型 → 模型評估與解釋（LOEO 留一事件交叉驗證）
5. **呈現層**：風險儀表板、異常事件時序視覺化、特徵重要性報告

## 目錄結構

```
PrecogRail/
├── src/                      pipeline 程式碼
│   ├── config.py               路徑、感測欄位、故障事件時間窗、train/test 切分等設定
│   ├── eda.py                  探索性資料分析
│   ├── clean.py                時間戳對齊、缺值處理、雜訊過濾
│   ├── features.py             滑動窗口統計量、交叉特徵、標籤對齊
│   ├── model_anomaly.py        Isolation Forest 無標籤異常偵測 baseline
│   ├── model_classifier.py     監督式分類（Logistic Regression / Random Forest / XGBoost）
│   ├── model_loeo.py           留一事件交叉驗證（LOEO）
│   └── visualize.py            風險儀表板、故障前兆案例圖、特徵重要性圖
├── data/                      原始與處理後資料（未納入版控，見下方「資料」章節）
│   ├── raw/                     原始 MetroPT-3 CSV 與資料說明 PDF
│   └── processed/               各階段輸出的 parquet/csv
├── outputs/figures/           已產出的圖表
├── docs/                      欄位對照表、方法論驗證報告、投稿文件
└── HackRail_企劃書.md         完整企劃書
```

## 資料

`data/` 未納入本 repo 版控（原始 + 處理後資料共約 775MB，其中多個檔案超過 GitHub 100MB 單檔限制）。要重新產生：

1. 下載 **MetroPT-3**（Metro do Porto Air Production Unit 感測資料集，公開的預測性維護資料集）的 `MetroPT3(AirCompressor).csv`，放到 `data/raw/metropt3/MetroPT3(AirCompressor).csv`。
2. 依序執行 `src/` 下的 pipeline（見下方「使用方式」），會自動產生 `data/processed/` 下的所有中繼檔案與 `outputs/figures/` 下的圖表。

## 安裝

需求：Python 3.10+（開發時使用 `pythoncore-3.14-64`）。

```bash
git clone https://github.com/lhy4290/PrecogRail.git
cd PrecogRail

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

## 使用方式

所有腳本皆從 `src/` 目錄下執行，並依序讀取 `config.py` 中定義的路徑與參數：

```bash
cd src

python eda.py                # 探索性資料分析
python clean.py              # 資料清洗，輸出 data/processed/cleaned.parquet
python features.py           # 特徵工程，輸出 data/processed/features.parquet
python model_anomaly.py      # Isolation Forest 異常偵測 baseline
python model_classifier.py   # 監督式分類模型比較（單一時間切分）
python model_loeo.py         # 留一事件交叉驗證（LOEO），輸出 data/processed/loeo_results.csv
python visualize.py          # 產出 outputs/figures/ 下所有圖表
```

> Windows 使用者注意：若系統上 `python` 別名指向失效的 WindowsApps 存根，請改用虛擬環境內的完整路徑執行，例如 `.venv\Scripts\python.exe eda.py`。

## 已知限制

- 徵件階段僅有桃捷資料欄位說明、無法取得實際資料 → 已用 MetroPT-3 驗證方法論可行性，待簽 NDA 後套用真實資料。
- 桃捷資料實際資料量與時間跨度未知 → 真實資料到手後應優先於 EDA 階段確認，若資料量不足以支撐監督式建模，退回以異常偵測為主要成果。
- MetroPT-3 驗證結果顯示僅 4 筆故障事件不足以支撐穩健監督式分類器 → 此為已知限制的具體驗證而非模型缺陷，詳見 [docs/methodology_findings.md](docs/methodology_findings.md)。

## 技術棧

Python、Pandas、NumPy、Matplotlib / Seaborn、scikit-learn（Isolation Forest、Random Forest、Logistic Regression）、XGBoost、LightGBM、imbalanced-learn（SMOTE）
