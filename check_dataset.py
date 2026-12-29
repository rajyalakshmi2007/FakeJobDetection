
import pandas as pd
import os

file_path = "dataset/DataSet.csv"

if os.path.exists(file_path):

    df = pd.read_csv(file_path)

    print("Dataset loaded successfully!")

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nTotal Duplicate Rows:")
    print(df.duplicated().sum())

    # Fake and Real Job Count
    print("\nJob Count:")

    if "fraudulent" in df.columns:

        print(df["fraudulent"].value_counts(dropna=False))

        print("\nUnique Values:")
        print(df["fraudulent"].unique())

        fake_jobs = (
            df["fraudulent"].astype(str).str.strip().str.lower() == "t"
        ).sum()

        real_jobs = (
            df["fraudulent"].astype(str).str.strip().str.lower() == "f"
        ).sum()

        print("\nFake Job Count:", fake_jobs)
        print("Real Job Count:", real_jobs)
        print("Total Job Count:", len(df))

    else:
        print("fraudulent column not found!")

    print("\nDataset Information:")
    df.info()

else:
    print("Dataset file not found!")
