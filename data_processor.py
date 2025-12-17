import pandas as pd
import os

# Configuration of Data Paths
RAW_DATA_PATH = "data/raw_data.csv"
CLEAN_DATA_PATH = "output/cleaned_data.csv"
SUMMARY_PATH = "output/summary_report.txt"


def process_data():
    df = pd.read_csv(RAW_DATA_PATH)
    print("Initial Info:")
    print(df.info())

    # DATA CLEANING & TRANSFORMATION
    df = df.dropna(subset=["Name"])

    # Fix Age column
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    df["Age"] = df["Age"].fillna(df["Age"].mean())
    df["Age"] = df["Age"].astype(int)

    # Fix Salary column
    df["Salary"] = pd.to_numeric(df["Salary"], errors="coerce")
    df["Salary"] = df["Salary"].fillna(df["Salary"].mean())

    # String cleaning
    df["Name"] = df["Name"].str.strip().str.title()
    df["Department"] = df["Department"].str.lower()

    # DATETIME HANDLING
    df["Join_Date"] = df["Join_Date"].astype(str).str.strip()

    df["Join_Date"] = pd.to_datetime(
        df["Join_Date"],
        errors="coerce",
        dayfirst=True,
        infer_datetime_format=True
    )

    df["Join_Month"] = df["Join_Date"].dt.month
    df["Join_Year"] = df["Join_Date"].dt.year
    df["Join_Day_Name"] = df["Join_Date"].dt.day_name()


    # CREATE OUTPUT DIRECTORY
    os.makedirs("output", exist_ok=True)

    # SEPARATE TABLES BY DATA TYPE
    numeric_df = df.select_dtypes(include=["number"])
    text_df = df.select_dtypes(include=["object"])
    datetime_df = df.select_dtypes(include=["datetime64[ns]"])

    numeric_df.to_csv("output/numeric_data.csv", index=False)
    text_df.to_csv("output/text_data.csv", index=False)
    datetime_df.to_csv("output/datetime_data.csv", index=False)

    # EXPORT CLEANED DATA & SUMMARY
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