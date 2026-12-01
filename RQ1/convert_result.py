import re
import csv
import pandas as pd


# ============================================================
# 檔案設定
# ============================================================

RUN_FILE = "2000_3sec.txt"      # LLM 執行紀錄
SOURCE_FILE = "test.csv"         # 原始答案卷
OUTPUT_FILE = "converted_result.csv"


# ============================================================
# 1. 讀取原始 test.csv
# ============================================================

source_df = pd.read_csv(
    SOURCE_FILE,
    encoding="utf-8-sig"
)

# ID 統一轉成字串
source_df["ID"] = source_df["ID"].astype(str)


# ============================================================
# 2. 建立 ID → Log 的對照表
# ============================================================

log_dict = dict(
    zip(
        source_df["ID"],
        source_df["Log"]
    )
)


# ============================================================
# 3. 讀取 LLM 執行紀錄
# ============================================================

with open(
    RUN_FILE,
    "r",
    encoding="utf-8"
) as f:

    text = f.read()


# ============================================================
# 4. 解析執行紀錄
# ============================================================

pattern = re.compile(
    r"\[\d+/\d+\]\s+ID=(\d+)"
    r"\s+LLM：\s*(Normal|Abnormal)"
    r"\s+GroundTruth：\s*(Normal|Abnormal)",
    re.MULTILINE
)


matches = pattern.findall(text)


print("=" * 60)
print("開始轉換")
print("=" * 60)

print(f"找到 LLM 作答紀錄：{len(matches)} 筆")


# ============================================================
# 5. 建立輸出資料
# ============================================================

results = []

for question_id, llm_result, ground_truth in matches:

    # 找原始 Log
    log = log_dict.get(question_id)

    if log is None:

        print(
            f"找不到 ID 對應的 Log：{question_id}"
        )

        continue


    results.append({
        "ID": question_id,
        "Log": log,
        "GroundTruth": ground_truth
    })


# ============================================================
# 6. 輸出 CSV
# ============================================================

result_df = pd.DataFrame(
    results,
    columns=[
        "ID",
        "Log",
        "GroundTruth"
    ]
)


result_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig",
    quoting=csv.QUOTE_MINIMAL
)


# ============================================================
# 7. 結果
# ============================================================

print()
print("=" * 60)
print("轉換完成")
print("=" * 60)

print(f"成功轉換：{len(result_df)} 筆")
print(f"輸出檔案：{OUTPUT_FILE}")