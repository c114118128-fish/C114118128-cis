import pandas as pd
import numpy as np

RANDOM_SEED = 42  # 固定 seed，任何隨機步驟都要用它，確保可重現
np.random.seed(RANDOM_SEED)

df = pd.read_csv("credit-dirty.csv")
raw_rows = len(df)

# TODO 逐欄檢查：每一欄都看過缺值、型別、格式、範圍、唯一性、類別是否一致。
#      檢查結果寫進 decision_log.md 第一張表——檢查過但不需要處理的欄位也要列。

print("=== 1. 逐欄檢查摘要 ===")
for col in df.columns:
    na_cnt = df[col].isna().sum()
    print(f"- {col}: 型別={df[col].dtype}, 缺值={na_cnt} 筆, 唯一值數={df[col].nunique()}")
print(f"- ID 整列完全重複筆數: {df.duplicated().sum()} 筆")
print(f"- default 與 LEAK_FUTURE_DEFAULT 完全一致比例: {(df['default'] == df['LEAK_FUTURE_DEFAULT']).mean()*100:.1f}%\n")

# TODO 依 decision_log.md 訂的規則逐欄處理。
#      有排除或隔離資料列的話，要印出筆數與原因，不要「安靜地」丟掉。

print("=== 2. 依規則逐欄處理 ===")

# (1) ID：排除空值與整列重複，並轉為字串
missing_id_count = df["ID"].isna().sum()
df = df.dropna(subset=["ID"]).copy()
print(f"排除 ID 為空值的列數: {missing_id_count} 筆（原因：匯出時編號遺失，無法對帳）")

dup_rows_count = df.duplicated().sum()
df = df.drop_duplicates().copy()
print(f"排除整列重複的列數: {dup_rows_count} 筆（原因：系統重複匯出兩次）")

df["ID"] = df["ID"].astype(int).astype(str)

# (2) AGE：將 -1 與 unknown 轉為缺失，新增補值標記後以合法年齡中位數補值並轉整數
df["AGE"] = pd.to_numeric(df["AGE"], errors="coerce")
df.loc[(df["AGE"] < 18) | (df["AGE"] > 100), "AGE"] = np.nan
df["AGE_is_imputed"] = df["AGE"].isna().astype(int)
age_median = int(df["AGE"].median())
print(f"[統計對照] AGE 補值前有效筆數={df['AGE'].notna().sum()}, 中位數={age_median}, 平均={df['AGE'].mean():.2f}")
df["AGE"] = df["AGE"].fillna(age_median).astype(int)
print(f"[統計對照] AGE 補值後筆數={len(df)}, 中位數={df['AGE'].median()}, 平均={df['AGE'].mean():.2f}")

# (3) MARITAL_STATUS：將 ?? 轉為缺失，新增補值標記後以合法類別眾數補值
df["MARITAL_STATUS"] = df["MARITAL_STATUS"].replace("??", np.nan)
df["MARITAL_STATUS_is_imputed"] = df["MARITAL_STATUS"].isna().astype(int)
marital_mode = df["MARITAL_STATUS"].mode()[0]
df["MARITAL_STATUS"] = df["MARITAL_STATUS"].fillna(marital_mode)

# (4) PAY_0：將 late 標記後保守對應為逾期 1 個月（1），並轉為整數
df["PAY_0_is_imputed"] = (df["PAY_0"] == "late").astype(int)
df["PAY_0"] = df["PAY_0"].replace("late", 1)
df["PAY_0"] = pd.to_numeric(df["PAY_0"], errors="coerce").astype(int)

# (5) BILL_AMT1：新增補值標記；無消費紀錄（PAY_0 == -2）補 0，其餘同步失敗缺值以中位數補值
df["BILL_AMT1_is_imputed"] = df["BILL_AMT1"].isna().astype(int)
bill_median = df["BILL_AMT1"].median()
print(f"[統計對照] BILL_AMT1 補值前有效筆數={df['BILL_AMT1'].notna().sum()}, 中位數={bill_median}, 平均={df['BILL_AMT1'].mean():.2f}")
df.loc[df["BILL_AMT1"].isna() & (df["PAY_0"] == -2), "BILL_AMT1"] = 0.0
df["BILL_AMT1"] = df["BILL_AMT1"].fillna(bill_median)
print(f"[統計對照] BILL_AMT1 補值後筆數={len(df)}, 中位數={df['BILL_AMT1'].median()}, 平均={df['BILL_AMT1'].mean():.2f}")

# (6) signup_at：統一轉為 ISO-8601 UTC 格式，無法解析的 not-a-date 設為 NaN
def parse_to_iso_utc(val):
    if pd.isna(val) or str(val).strip() == "not-a-date":
        return np.nan
    s = str(val).strip()
    try:
        if len(s) == 10 and "/" in s:
            dt = pd.to_datetime(s, format="%m/%d/%Y", utc=True)
        else:
            dt = pd.to_datetime(s, utc=True)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return np.nan

df["signup_at"] = df["signup_at"].apply(parse_to_iso_utc)

# (7) default 與 LEAK_FUTURE_DEFAULT：確保為整數 0/1，保留欄位不刪除
df["default"] = df["default"].astype(int)
df["LEAK_FUTURE_DEFAULT"] = df["LEAK_FUTURE_DEFAULT"].astype(int)

# 計算 QA 驗收定義的 missing_rate
core_cols = ["ID", "PAY_0", "default"]
missing_core_rows = df[core_cols].isna().any(axis=1).sum()
qa_missing_rate = (missing_core_rows / len(df)) * 100

print("\n=== 3. 轉換結果摘要 ===")
print(f"處理後總列數: {len(df)}")
print(f"被排除總列數: {raw_rows - len(df)}")
print(f"QA 定義 missing_rate (ID/PAY_0/default 任一缺值比例): {qa_missing_rate:.2f}%")
print(f"清洗後仍有空值的欄位: signup_at 共 {df['signup_at'].isna().sum()} 筆 ({df['signup_at'].isna().mean()*100:.2f}%)")

# 輸出檔案必須包含 ID, PAY_0, default（系統會檢查），
# 其他欄位也要留著（不要整欄刪掉）；各欄的型別與範圍要符合「欄位規格」檔。
df.to_csv("credit-clean.csv", index=False)
