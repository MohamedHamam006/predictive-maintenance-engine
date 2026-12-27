from pathlib import Path  # Import Path to safely handle file paths on the PC
import pandas as pd  # Import pandas and rename it to pd to work with CSV tables

DATA_PATH = Path("data") / "ai4i2020.csv"  # Build the path data/ai4i2020.csv

df = pd.read_csv(DATA_PATH)  # Read the CSV file and load it into a DataFrame (in-memory table)

print("NUMERO RIGHE E COLONNE:", df.shape)  # Print (rows, columns) to check the dimensions
print("\nNOMI COLONNE:")  # Print an empty line + title for the column names
print(df.columns.tolist())  # Convert column names into a list and print them

print("\nPRIME 5 RIGHE:")  # Print a header for the data preview
print(df.head(5).to_string())  # Print the first 5 rows without truncating columns

print("\nVALORI MANCANTI PER COLONNA:")  # Print a header for the null values check
print(df.isna().sum())  # Count how many empty cells (NaN) are in each column
print("\nDISTRIBUZIONE TYPE:")  # Header for counting product types (L, M, H)
print(df["Type"].value_counts())  # Count how many rows exist for each value of Type

print("\nDISTRIBUZIONE MACHINE FAILURE:")  # Header for total failures vs healthy machines
print(df["Machine failure"].value_counts())  # Count how many 0s and 1s are in the target column

failure_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]  # List of columns with individual failure types
print("\nCONTEGGIO SINGOLI GUASTI:")  # Header for individual failure types
print(df[failure_cols].sum())  # Sum the 1s in each failure column to see their frequency

print("\nRIGHE DUPLICATE:", df.duplicated().sum())  # Count any identical duplicate rows
