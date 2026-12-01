import re
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# 檔案設定
# ==========================================

INPUT_FILE = "2000_3sec.txt"
OUTPUT_FILE = "answer_comparison.csv"


# ==========================================
# 讀取 TXT
# ==========================================

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    text = f.read()


# ==========================================
# 找出每一題
#
# 例如：
#
# [5/2000] ID=1117842440
#     LLM：Abnormal
#     GroundTruth：Normal
#
# ==========================================

pattern = re.compile(
    r"\[(\d+)/(\d+)\]\s+ID=(\d+)"
    r"\s+LLM：\s*(Normal|Abnormal)"
    r"\s+GroundTruth：\s*(Normal|Abnormal)",
    re.MULTILINE
)

matches = pattern.findall(text)


# ==========================================
# 建立結果
# ==========================================

results = []

for question_number, total_number, question_id, llm_answer, ground_truth in matches:

    if llm_answer == ground_truth:
        result = "正確"
    else:
        result = "錯誤"

    results.append({
        "Question": int(question_number),
        "ID": question_id,
        "LLM_Result": llm_answer,
        "GroundTruth": ground_truth,
        "Result": result
    })


# ==========================================
# 建立 DataFrame
# ==========================================

df = pd.DataFrame(results)


# ==========================================
# 統計
# ==========================================

total_answered = len(df)

correct_count = len(
    df[df["Result"] == "正確"]
)

wrong_count = len(
    df[df["Result"] == "錯誤"]
)


# ==========================================
# Accuracy / Precision / Recall / F1
# ==========================================

if total_answered > 0:

    y_true = df["GroundTruth"]
    y_pred = df["LLM_Result"]

    # Abnormal 作為正類別
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        pos_label="Abnormal",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label="Abnormal",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label="Abnormal",
        zero_division=0
    )

    # 混淆矩陣
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=["Normal", "Abnormal"]
    )

else:

    accuracy = 0
    precision = 0
    recall = 0
    f1 = 0

    cm = [[0, 0], [0, 0]]


# ==========================================
# 輸出結果
# ==========================================

print("=" * 55)
print("答案比對完成")
print("=" * 55)

print(f"總作答題數：{total_answered}")
print(f"答對題數：{correct_count}")
print(f"答錯題數：{wrong_count}")

print("-" * 55)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("-" * 55)

print("混淆矩陣：")
print("                 預測 Normal   預測 Abnormal")
print(f"實際 Normal      {cm[0][0]:>8}      {cm[0][1]:>8}")
print(f"實際 Abnormal    {cm[1][0]:>8}      {cm[1][1]:>8}")

print("-" * 55)

print(f"詳細比對結果已輸出至：{OUTPUT_FILE}")


# ==========================================
# 儲存詳細結果
# ==========================================

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)