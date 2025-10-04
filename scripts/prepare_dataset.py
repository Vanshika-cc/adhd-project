import pandas as pd
import numpy as np
import nibabel as nib
from pathlib import Path
import pickle

def prepare_small_dataset(
    pheno_file="phenos/KKI_phenotypic.csv",
    data_dir="data_downloaded/adhd200-preprocessed/KKI",
    n_adhd=10,
    n_control=10,
    output_file="data/small_dataset.pkl"
):
    """
    Prepare a small dataset for initial training.
    
    Args:
        pheno_file: Path to phenotypic CSV
        data_dir: Path to brain scans
        n_adhd: Number of ADHD subjects
        n_control: Number of control subjects
        output_file: Where to save the dataset
    """
    
    print("🧠 PREPARING SMALL ADHD DATASET")
    print("=" * 60)
    
    # Load phenotypic data
    df = pd.read_csv(pheno_file)
    print(f"✅ Loaded {len(df)} subjects from phenotypic file")
    
    # Separate ADHD and Control
    adhd_subjects = df[df['DX'] == 1]['ScanDir ID'].values
    control_subjects = df[df['DX'] == 0]['ScanDir ID'].values
    
    print(f"   ADHD available: {len(adhd_subjects)}")
    print(f"   Control available: {len(control_subjects)}")
    
    # Select subset
    selected_adhd = adhd_subjects[:n_adhd]
    selected_control = control_subjects[:n_control]
    
    print(f"\n📊 Selected {n_adhd} ADHD + {n_control} Control subjects")
    
    # Load brain scans
    data_dir = Path(data_dir)
    images = []
    labels = []
    subject_ids = []
    
    print("\n🔄 Loading brain scans...")
    
    # Load ADHD subjects
    for subject_id in selected_adhd:
        img_path = data_dir / f"sub-{subject_id}" / f"normalized_resampled_128_sub-{subject_id}_T1_biascorr_brain.nii"
        
        if img_path.exists():
            img = nib.load(str(img_path))
            data = img.get_fdata()
            
            images.append(data)
            labels.append(1)  # ADHD
            subject_ids.append(subject_id)
            print(f"   ✓ Loaded ADHD subject {subject_id}")
        else:
            print(f"   ✗ Missing: {subject_id}")
    
    # Load Control subjects
    for subject_id in selected_control:
        img_path = data_dir / f"sub-{subject_id}" / f"normalized_resampled_128_sub-{subject_id}_T1_biascorr_brain.nii"
        
        if img_path.exists():
            img = nib.load(str(img_path))
            data = img.get_fdata()
            
            images.append(data)
            labels.append(0)  # Control
            subject_ids.append(subject_id)
            print(f"   ✓ Loaded Control subject {subject_id}")
        else:
            print(f"   ✗ Missing: {subject_id}")
    
    # Convert to numpy arrays
    X = np.array(images)
    y = np.array(labels)
    
    print(f"\n✅ Dataset prepared:")
    print(f"   Shape: {X.shape}")
    print(f"   Labels: {np.sum(y==1)} ADHD, {np.sum(y==0)} Control")
    print(f"   Data range: [{X.min():.2f}, {X.max():.2f}]")
    
    # Save dataset
    Path(output_file).parent.mkdir(exist_ok=True)
    
    dataset = {
        'X': X,
        'y': y,
        'subject_ids': subject_ids,
        'shape': X.shape,
        'n_adhd': np.sum(y==1),
        'n_control': np.sum(y==0)
    }
    
    with open(output_file, 'wb') as f:
        pickle.dump(dataset, f)
    
    print(f"\n💾 Saved dataset to: {output_file}")
    print(f"   File size: {Path(output_file).stat().st_size / (1024*1024):.1f} MB")
    
    return X, y, subject_ids


if __name__ == "__main__":
    X, y, ids = prepare_small_dataset(
        n_adhd=10,
        n_control=10
    )
    print("\n✅ Dataset ready for training!")