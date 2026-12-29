
import pandas as pd
import os

# Load original dataset
file_path = "dataset/DataSet.csv"

if os.path.exists(file_path):

    df = pd.read_csv(file_path)

    print("Original Dataset Shape:", df.shape)

    # Step 1: Check missing values
    print("\nMissing Values Before Cleaning:")
    print(df.isnull().sum())

    # Step 2: Check duplicate rows
    print("\nTotal Duplicate Rows Before Cleaning:")
    print(df.duplicated().sum())

    # Step 3: Remove duplicate rows
    df = df.drop_duplicates()

    # Step 4: Handle missing values
    text_columns = df.select_dtypes(include=["object", "str"]).columns

    for column in text_columns:
        df[column] = df[column].fillna("Not Available")

    # Step 5: Check missing values after cleaning
    print("\nMissing Values After Cleaning:")
    print(df.isnull().sum())

    # Step 6: Check duplicates after cleaning
    print("\nDuplicate Rows After Cleaning:")
    print(df.duplicated().sum())

    # Step 7: Display cleaned dataset shape
    print("\nCleaned Dataset Shape:", df.shape)

    # Step 8: Save cleaned dataset
    df.to_csv("dataset/cleaned_dataset.csv", index=False)

    print("\nCleaned Dataset Saved Successfully!")

else:
    print("Dataset file not found!")
