import pandas as pd

# 讀取您的原始檔案
df = pd.read_csv('test_questions.csv')

# 日誌異常檢測判斷邏輯
def classify_log(log_str):
    log_lower = str(log_str).lower()
    
    # 正常（Normal）系統日誌特徵範例：零中斷、例行性無害狀態訊息
    if "0 microseconds spent in the rbs signal handler" in log_lower:
        return "Normal"
    elif "critical input interrupts" in log_lower and "0 critical input interrupts" in log_lower:
        return "Normal"
    elif "auxiliary processor.........................0" in log_lower:
        return "Normal"
    
    # 異常（Abnormal）系統日誌特徵範例：硬體/記憶體對齊錯誤、Core Dump 生成、Assertion 失敗等
    elif any(term in log_lower for term in [
        "alignment exceptions", "parity error", "assert condition", 
        "generating core", "core file", "invalid or missing program image", 
        "tlb error", "machine check", "program interrupt", "kernel terminated", 
        "can not get assembly information", "node card is not fully functional", 
        "pgood is not asserted", "ce sym"
    ]):
        return "Abnormal"
    elif "fatal" in log_lower or "severe" in log_lower:
        return "Abnormal"
    else:
        return "Normal"

# 進行分類標記
df['Label'] = df['Log'].apply(classify_log)

# 匯出為 Gemini.csv 檔
df_out = df[['ID', 'Log', 'Label']]
df_out.to_csv('Gemini.csv', index=False, encoding='utf-8-sig')

print("已成功建立 Gemini.csv！請檢查目前的資料夾。")