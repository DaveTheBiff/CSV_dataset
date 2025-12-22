import pandas as pd
import os
from sklearn.linear_model import LinearRegression
from datetime import datetime

# Configuration of Data Paths
RAW_DATA_PATH = "data/raw_data.csv"
CLEAN_DATA_PATH = "output/cleaned_data.csv"
SUMMARY_PATH = "output/statistical_summary_report.txt"

def parse_date_safe(value):
    if pd.isna(value):
        return pd.NaT

    value = str(value).strip()

    formats = [
        "%d/%m/%Y",   # 12/01/2023
        "%d-%m-%Y",   # 05-03-2022
        "%Y/%m/%d",   # 2021/07/20
        "%d %b %Y",   # 01 Feb 2024
        "%Y.%m.%d"    # 2023.11.15
    ]

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue

    return pd.NaT


def process_data():
    df = pd.read_csv(RAW_DATA_PATH)
    print("Initial Info:")
    print(df.info())

    # cleaning
    df = df.dropna(subset=["Name"])

    df["Name"] = df["Name"].str.strip().str.title()
    df["Department"] = df["Department"].str.strip().str.lower()

    # fixing age (string → int)
    age_map = {
        "twenty": 20,
        "thirty": 30,
        "forty": 40,
        "forty five": 45
    }

    df["Age"] = (
        df["Age"]
        .astype(str)
        .str.lower()
        .replace(age_map)
    )

    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")

    # fixing salary (prediction)
    df["Salary"] = pd.to_numeric(df["Salary"], errors="coerce")

    dept_dummies = pd.get_dummies(df["Department"], prefix="dept")
    model_df = pd.concat([df[["Age", "Salary"]], dept_dummies], axis=1)

    train_data = model_df.dropna(subset=["Salary"])
    predict_data = model_df[model_df["Salary"].isna()]

    if not predict_data.empty:
        X_train = train_data.drop(columns="Salary")
        y_train = train_data["Salary"]

        model = LinearRegression()
        model.fit(X_train, y_train)

        X_predict = predict_data.drop(columns="Salary")
        predicted_salary = model.predict(X_predict)

        df.loc[df["Salary"].isna(), "Salary"] = predicted_salary

    df["Salary"] = df["Salary"].round(0).astype(int)

    # FIX JOIN DATE (robust + uniform)
    df["Join_Date"] = df["Join_Date"].apply(parse_date_safe)
    df["Join_Date"] = df["Join_Date"].dt.strftime("%Y-%m-%d")

    # OUTPUT FILES
    os.makedirs("output", exist_ok=True)

    df.to_csv(CLEAN_DATA_PATH, index=False)

    summary = df.describe(include="all")
    with open(SUMMARY_PATH, "w") as f:
        f.write("Statistical Summary Report\n")
        f.write("==========================\n\n")
        f.write(summary.to_string())

    print("\nCleaned Info:")
    print(df.info())
    print("Cleaned data saved to:", CLEAN_DATA_PATH)
    print("Summary report saved to:", SUMMARY_PATH)


if __name__ == "__main__":
    process_data()