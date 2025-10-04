import pandas as pd
import glob
import os

# Read all CSVs - use forward slashes (works on Windows too)
csv_files = glob.glob("phenos/*.csv")
dfs = []

for csv_file in csv_files:
    df = pd.read_csv(csv_file)
    dfs.append(df)

# Combine all
df_all = pd.concat(dfs, ignore_index=True)

# Keep only subjects with valid DX (0 or 1)
# 0 = Control, 1 = ADHD (we'll simplify to binary classification)
df_filtered = df_all[df_all['DX'].isin([0, 1])].copy()

# Create binary label: 0=Control, 1=ADHD
df_filtered['label'] = df_filtered['DX']

# Select relevant columns and rename
df_filtered['subject_id'] = df_filtered['ScanDir ID'].astype(str)
df_filtered['age'] = df_filtered['Age']
df_filtered['sex'] = df_filtered['Gender']  # 0=male, 1=female
df_filtered['iq'] = df_filtered['Full4 IQ'].fillna(df_filtered['Full2 IQ'])

# Keep only necessary columns
df_manifest = df_filtered[['subject_id', 'Site', 'age', 'sex', 'iq', 'label']].copy()

# Drop rows with missing critical data
df_manifest = df_manifest.dropna(subset=['age', 'label'])

# Balance dataset: take equal ADHD and Control
adhd = df_manifest[df_manifest['label'] == 1]
control = df_manifest[df_manifest['label'] == 0]

n_samples = min(len(adhd), len(control), 100)  # Take up to 100 from each class

adhd_sample = adhd.sample(n=n_samples, random_state=42)
control_sample = control.sample(n=n_samples, random_state=42)

df_balanced = pd.concat([adhd_sample, control_sample]).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Total subjects after filtering: {len(df_manifest)}")
print(f"ADHD subjects: {len(adhd)}")
print(f"Control subjects: {len(control)}")
print(f"\nBalanced sample: {len(df_balanced)} subjects")
print(f"  ADHD: {(df_balanced['label']==1).sum()}")
print(f"  Control: {(df_balanced['label']==0).sum()}")

# Save manifest
df_balanced.to_csv("manifest_selected.csv", index=False)
print("\nManifest saved to manifest_selected.csv")
print("\nFirst few rows:")
print(df_balanced.head())


# Create smaller 50-subject version for faster download/training
print("\n" + "="*60)
print("Creating smaller 50-subject manifest...")
print("="*60)

adhd_50 = df_balanced[df_balanced['label'] == 1].head(25)
control_50 = df_balanced[df_balanced['label'] == 0].head(25)

df_small = pd.concat([adhd_50, control_50]).sample(frac=1, random_state=42).reset_index(drop=True)

df_small.to_csv("manifest_50.csv", index=False)
print(f"\nCreated manifest_50.csv with {len(df_small)} subjects")
print(f"  ADHD: {(df_small['label']==1).sum()}")
print(f"  Control: {(df_small['label']==0).sum()}")

print("\nSubject IDs to download (copy these):")
for idx, subj_id in enumerate(df_small['subject_id'].tolist(), 1):
    print(f"{idx}. {subj_id}")