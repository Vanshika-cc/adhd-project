import pandas as pd
import os

# Read the three CSVs you downloaded
csv_files = [
    'phenos/KKI_phenotypic.csv',
    'phenos/NYU_phenotypic.csv', 
    'phenos/NeuroIMAGE_phenotypic.csv'
]

for csv_file in csv_files:
    print(f"\n{'='*60}")
    print(f"File: {csv_file}")
    print('='*60)
    
    df = pd.read_csv(csv_file)
    
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nShape: {df.shape} (rows, columns)")
    print(f"\nFirst 3 rows:")
    print(df.head(3))
    
    # Check for label/diagnosis column
    possible_label_cols = ['DX', 'diagnosis', 'label', 'ADHD', 'DX_TEXT']
    for col in possible_label_cols:
        if col in df.columns:
            print(f"\nLabel column '{col}' values:")
            print(df[col].value_counts())