# 伺服器健康監控與自動預警系統之研究

> 大型語言模型（LLM）能否在零樣本條件下分析系統日誌並判斷異常？以 BGL 超級電腦日誌檢驗模型是否被 `error`、`fatal` 等**嚴重性關鍵字**誤導。

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Model](https://img.shields.io/badge/Model-Llama--3.1--8B--Instruct-orange)
![Dataset](https://img.shields.io/badge/Dataset-BGL%20(LogHub)-green)

---

## 目錄

- [專案簡介](#專案簡介)
- [研究問題與目的](#研究問題與目的)
- [實驗分為兩階段](#實驗分為兩階段)
- [第一階段：Llama 3.1 70B × HDFS](#第一階段llama-31-70b--hdfs)
- [第二階段：Llama 3.1 8B × BGL](#第二階段llama-31-8b--bgl)
  - [資料集與標註規則](#資料集與標註規則)
  - [四階段自動化實驗流程](#四階段自動化實驗流程)
  - [語意抑制關鍵字提示詞](#語意抑制關鍵字提示詞)
  - [嚴重性關鍵字出現頻率](#嚴重性關鍵字出現頻率)
  - [實驗結果](#實驗結果)
  - [結果分析](#結果分析)
- [結論與後續改進](#結論與後續改進)
- [專案結構](#專案結構)
- [使用方式](#使用方式)
- [檔案格式說明](#檔案格式說明)
- [完整報告](#完整報告)

---

## 專案簡介

隨著雲端與分散式系統規模擴大，系統產生的日誌與效能分析資料已成為觀察系統健康狀態的重要依據。傳統監控仰賴人工設定門檻值，難以自動辨識複雜異常；LLM 具備語意理解能力，被視為可行的自動化診斷方案。

本專案以**零樣本（Zero-shot）**、**不經微調**的方式，檢驗 LLM 在系統日誌異常偵測上的能力與侷限，並進一步探討模型是真正理解日誌語意，還是僅依賴嚴重性關鍵字做表層判斷。

## 研究問題與目的

**研究問題**

1. LLM 在未微調的條件下，能否有效分析系統日誌並判斷異常？
2. 資料輸入規模（小樣本 vs. 大樣本）是否影響偵測效果？
3. 模型的判斷是否過度依賴 `error`、`fatal`、`failed` 等嚴重性關鍵字？

**研究目的**

- 驗證 LLM 在零樣本條件下進行異常偵測的可行性
- 探討資料規模對 Precision、Recall、F1-score 的影響
- 建立 LLM 於系統異常偵測任務的基準效能，作為後續研究的比較基線
- 以統計檢定與類別不平衡分析，評估結果的可靠性

## 實驗分為兩階段

| 階段 | 模型 | 資料集 | 重點 |
| --- | --- | --- | --- |
| 第一階段（初步實驗） | Llama 3.1 70B | HDFS | 驗證零樣本異常偵測可行性、比較 100 / 2000 筆規模差異 |
| 第二階段（補充實驗） | Llama-3.1-8B-Instruct | BGL | 標籤隔離防止洩漏、語意抑制提示詞、關鍵字干擾分析 |

---

## 第一階段：Llama 3.1 70B × HDFS

**設定**

- 模型：Llama 3.1 70B，參數全面固定，最大輸出長度 128，啟用禁止重複輸出機制
- 資料：真實分散式系統 HDFS 日誌，未經人工平衡處理
  - 小樣本組：100 筆，正常與異常約 1:1
  - 大樣本組：2000 筆，真實不平衡分布
- 任務：依單一 Block 的紀錄序列做二元分類，僅輸出 `Normal` 或 `Anomalous`
- 提示詞：全程固定同一組，作為控制變數

```text
You are a system anomaly detection expert. Given a complete block log sequence, you must judge the operating state of the distributed system. Rule: Only output a single word without any extra explanations, notes or symbols. Optional output word: Normal / Anomalous
```

**結果**

| 指標 | 100 筆（小樣本／均衡） | 2000 筆（大樣本／真實不平衡） |
| --- | --- | --- |
| Accuracy | 0.56 | 0.56 |
| Alerts Precision | 0.53 | 0.64 |
| Alerts Recall | 0.74 | 0.80 |
| F1 score | 0.62 | 0.71 |

- 兩組整體正確率持平，但大樣本組的 Precision、Recall、F1-score 皆較佳
- 零樣本 LLM 具基礎異常辨識能力，能辨識 `Exception`、`EOF`、IO 錯誤等**具明顯特徵**的異常
- 侷限：對**無錯誤關鍵字**、僅由行為缺失或順序異常構成的**隱性異常**容易漏判

> 第一階段的 HDFS 資料與程式未收錄於本倉庫，此處僅整理報告中的結果。

---

## 第二階段：Llama 3.1 8B × BGL

為了釐清模型是否真正理解日誌語意，而非只看 `error`、`fatal` 等字眼，第二階段調整了資料集、模型與實驗流程，並加入**標籤洩漏（Label Leakage）防護**。

### 資料集與標註規則

使用 [LogHub](https://github.com/logpai/loghub) 提供的 BlueGene/L 超級電腦日誌 `BGL_2k.log`（2,000 筆），記錄硬體與核心運作狀態。原始人工標註（Ground Truth）規則：

| 標註類別 | 日誌開頭識別特徵 | 說明 |
| --- | --- | --- |
| **Normal（正常）** | 開頭標記為 `-` | 非警報訊息。即使內含 `error` 字樣（如 `instruction cache parity error corrected`），語意為已修正，仍屬正常 |
| **Abnormal（異常）** | 無 `-` 標記，或出現 `APPREAD`、`KERNDTLB` 等代碼 | 實際發生的警報訊息（Alert Message） |

2000 筆中：**Normal 1,857 筆、Abnormal 143 筆**（嚴重類別不平衡）。

範例：

```text
# Normal
- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected

# Abnormal
KERNDTLB 1118536327 2005.06.11 R30-M0-N9-C:J16-U01 2005-06-11-17.32.07.581048 R30-M0-N9-C:J16-U01 RAS KERNEL FATAL data TLB error interrupt
```

### 四階段自動化實驗流程

```mermaid
flowchart LR
    A["BGL_2k.log<br/>原始日誌"] -->|"步驟 1<br/>解析並轉為 CSV"| B["test.csv<br/>答案卷（含標籤）"]
    B -->|"步驟 2<br/>移除標籤"| C["test_questions.csv<br/>題目卷"]
    C -->|"步驟 3<br/>LLM 推論"| D["2000_3sec.txt<br/>作答紀錄"]
    D -->|"步驟 4<br/>逐筆比對與計分"| E["Accuracy / Precision<br/>Recall / F1 / 混淆矩陣"]
    B -.->|"提供 Ground Truth"| E
```

| 步驟 | 名稱 | 說明 |
| --- | --- | --- |
| 1 | 收集與格式轉換 | 解析 `BGL_2k.log` 欄位，轉為結構化 `test.csv`（2,000 筆） |
| 2 | 建立答案卷與題目卷 | `test.csv` 保留標籤作為答案卷；移除標籤另存 `test_questions.csv` 作為題目卷 |
| 3 | LLM 推論作答 | 將題目卷輸入 `Llama-3.1-8B-Instruct`，以 Prompt 指示分類 |
| 4 | 自動比對與量化評估 | 與答案卷逐筆比對，計算 Accuracy、Precision、Recall、F1 與混淆矩陣 |

> 題目卷不含標籤，模型在推論時看不到答案，以此避免標籤洩漏。

**模型選用**：`meta-llama/Llama-3.1-8B-Instruct`（Hugging Face 開源指令微調模型），支援 128K 上下文視窗，可雲端 API 呼叫或本地 GPU 部署，適合兼顧部署成本與資料隱私的場景。

### 語意抑制關鍵字提示詞

為了引導模型依整筆日誌的完整語意判斷、抑制「見到負面字眼就判異常」的傾向，System Prompt 設計如下：

```text
You are a system log anomaly detection expert.

Your task is to classify the given system log into exactly one of two categories: Normal /Abnormal

Analyze the log based only on the information contained in the log. Do not use any external information. Do not assume that specific words such as "error", "fatal", "failed", or "warning" automatically mean that the log is abnormal. You must make the classification based on your analysis of the entire log. Output only one label: Normal or Abnormal
```

### 嚴重性關鍵字出現頻率

掃描 7 項常見嚴重性關鍵字在測試集中出現的筆數：

| 嚴重性關鍵字 | 100 筆資料集 | 2,000 筆資料集 |
| --- | --- | --- |
| error | 12 | 273 |
| fatal | 4 | 347 |
| failed | 3 | 36 |
| warning | 0 | 13 |
| exception | 0 | 13 |
| critical | 0 | 77 |
| panic | 0 | 2 |

此外，人工標註為 **Normal** 的紀錄中，仍有 `error`（13.65%）、`fatal`（17.35%）、`failed`（1.80%）等關鍵字，這正是檢驗「關鍵字干擾」的關鍵。

### 實驗結果

**有效分類統計**

| 測試規模 | 總筆數 | 有效分類 | 無效（無法解析） | 有效分類率 |
| --- | --- | --- | --- | --- |
| 100 筆 | 100 | 83 | 17 | 83.00% |
| 2,000 筆 | 2,000 | 695 | 1,305 | 34.75% |

**評估指標（Abnormal 為正類別，僅計有效分類）**

| 指標 | 100 筆 | 2,000 筆 |
| --- | --- | --- |
| Accuracy | 0.0241 | 0.0964 |
| Precision | 0.0241 | 0.0951 |
| Recall | 1.0000 | 1.0000 |
| F1 Score | 0.0471 | 0.1737 |

**混淆矩陣**

100 筆：

| | 預測 Normal | 預測 Abnormal |
| --- | ---: | ---: |
| **實際 Normal** | 0 | 81 |
| **實際 Abnormal** | 0 | 2 |

2,000 筆：

| | 預測 Normal | 預測 Abnormal |
| --- | ---: | ---: |
| **實際 Normal** | 1 | 628 |
| **實際 Abnormal** | 0 | 66 |

<details>
<summary>實驗輸出截圖（點擊展開）</summary>

**100 筆測試**

![100 筆測試數據](assets/fig3-1_100samples.png)

**2,000 筆測試**

![2000 筆測試數據](assets/fig3-2_2000samples.png)

</details>

### 結果分析

1. **嚴重的 Abnormal 預測偏向**
   100 筆中 81 筆實際為 Normal 的日誌**全數**被判為 Abnormal；2,000 筆中 629 筆 Normal 有 628 筆被判為 Abnormal。所有真正的異常都被抓出（Recall = 1.0），但偽陽性（False Positive）極高，使 Precision 與 Accuracy 大幅下降。
2. **關鍵字干擾**
   例如 `RAS KERNEL INFO instruction cache parity error corrected` 雖含 `error`，實際語意是硬體同位元錯誤**已自動修正**，屬正常資訊。即使 System Prompt 已明確要求不可單憑特定字詞判定異常，預訓練模型對負面字彙的強烈先驗連結，仍可能主導分類決策。
3. **大規模推論下輸出格式遵循率下降**
   有效分類率從 100 筆的 83.00% 降到 2,000 筆的 34.75%。8B 規模模型在長批次推論下，容易輸出額外解釋或非單一標籤的內容，導致無法解析。

---

## 結論與後續改進

- 零樣本 LLM 對具明顯特徵的異常有基礎辨識能力，但對隱性異常易漏判（第一階段）。
- 在 BGL 資料集上，Llama-3.1-8B-Instruct 即使經過語意抑制提示詞，仍明顯偏向將含負面關鍵字的 Normal 日誌判為 Abnormal（第二階段）。
- 後續可嘗試：
  - **輸出格式控制**：正則表達式後處理、結構化輸出限制（JSON Schema）
  - **Few-shot Prompting**：提供「含 error 字樣但屬正常」的範例
  - **更大模型或微調**：比較不同規模／微調模型的關鍵字依賴程度
  - **關鍵字遮蔽（Masking）實驗**：移除或替換嚴重性關鍵字，量化各關鍵字對模型判斷的影響

---

## 專案結構

```text
.
├── README.md
├── assets/                          # 報告圖片
│   ├── fig3-1_100samples.png
│   └── fig3-2_2000samples.png
├── data/
│   ├── BGL_2k.log                   # BGL 原始日誌（2,000 筆）
│   ├── alerts.log                   # 異常（警報）樣本節錄
│   ├── non_alerts.log               # 正常樣本節錄
│   ├── merged_100.log               # 正常與異常合併的 100 筆小樣本
│   ├── test.csv                     # 答案卷：ID, Log, GroundTruth（2,000 筆）
│   ├── 2000_3sec.txt                # LLM 推論作答紀錄（2,000 題）
│   ├── converted_result.csv         # 有效作答題目的原始 Log 與答案（695 筆）
│   └── answer_comparison.csv        # 逐題比對結果（695 筆）
├── src/
│   ├── convert_result.py            # 作答紀錄 → 含 Log 與答案的 CSV
│   ├── questionanswer.py            # 逐題比對並計算評估指標
│   └── process.py                   # 關鍵字規則式分類腳本（輸出 Gemini.csv）
└── docs/
    └── 伺服器健康監控與自動預警系統之研究.docx   # 完整專題報告
```

## 使用方式

### 環境需求

```bash
pip install pandas scikit-learn
```

### 1. 將作答紀錄轉為含原始 Log 的結果檔

讀取 `2000_3sec.txt` 與 `test.csv`，輸出 `converted_result.csv`：

```bash
python src/convert_result.py
```

### 2. 逐題比對並計算指標

解析 `2000_3sec.txt`，輸出 `answer_comparison.csv`，並在終端機印出 Accuracy / Precision / Recall / F1 與混淆矩陣：

```bash
python src/questionanswer.py
```

預期輸出（節錄）：

```text
Accuracy  : 0.0964
Precision : 0.0951
Recall    : 1.0000
F1 Score  : 0.1737
                 預測 Normal   預測 Abnormal
實際 Normal             1           628
實際 Abnormal           0            66
```

### 3. 關鍵字規則式分類（對照用）

`process.py` 讀取 `test_questions.csv`（`test.csv` 移除 `GroundTruth` 欄位後的題目卷），以關鍵字規則分類並輸出 `Gemini.csv`：

```bash
python src/process.py
```

> 腳本以相對路徑讀寫檔案，請在存放對應 CSV 的資料夾內執行，或自行調整檔案路徑設定。

## 檔案格式說明

**作答紀錄 `2000_3sec.txt`**：每題一個區塊，`convert_result.py` 與 `questionanswer.py` 以正規表達式解析，結尾附整體統計與混淆矩陣。無法解析為單一標籤的題目不會出現在區塊中，這也是有效分類只有 695 筆的原因。

```text
[1/2000] ID=1117838570
    LLM：Abnormal
    GroundTruth：Normal
```

**`test.csv`／`converted_result.csv`**

| 欄位 | 說明 |
| --- | --- |
| `ID` | 日誌的 Unix 時間戳記（作為題目編號） |
| `Log` | 去除開頭標記後的日誌內容 |
| `GroundTruth` | 人工標註：`Normal` / `Abnormal` |

**`answer_comparison.csv`**

| 欄位 | 說明 |
| --- | --- |
| `Question` | 題號（對應 `[n/2000]`） |
| `ID` | 日誌 ID |
| `LLM_Result` | 模型回答 |
| `GroundTruth` | 標準答案 |
| `Result` | `正確` / `錯誤` |

## 完整報告

完整的研究背景、方法與討論請參閱 [`docs/伺服器健康監控與自動預警系統之研究.docx`](docs/伺服器健康監控與自動預警系統之研究.docx)。

## 資料來源

- BGL 資料集：[LogHub](https://github.com/logpai/loghub)（Oliner & Stearley, *What Supercomputers Say: A Study of Five System Logs*, DSN 2007）
- 模型：[meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
