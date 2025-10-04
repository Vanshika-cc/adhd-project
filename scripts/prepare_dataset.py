import pandas as pd
import numpy as np
import nibabel as nib
from pathlib import Path
import pickle

def prepare_dataset(
    pheno_file="phenos/KKI_phenotypic.csv",
    data_dir="data_downloaded/adhd200-preprocessed/KKI",
    n_adhd=16,
    n_control=20,
    output_file="data/medium_dataset.pkl"
):
    """
    Prepare KKI dataset for training with limited subjects.
    
    Args:
        pheno_file: Path to phenotypic CSV
        data_dir: Path to brain scans
        n_adhd: Number of ADHD subjects to load
        n_control: Number of Control subjects to load
        output_file: Where to save the dataset
    """
    
    print("Loading KKI dataset (limited subjects for memory constraints)...")
    print("=" * 60)
    
    # Load phenotypic data
    df = pd.read_csv(pheno_file)
    print(f"Found {len(df)} subjects in phenotypic file")
    
    # Separate ADHD and Control
    adhd_subjects = df[df['DX'] == 1]['ScanDir ID'].values
    control_subjects = df[df['DX'] == 0]['ScanDir ID'].values
    
    print(f"Available - ADHD: {len(adhd_subjects)}, Control: {len(control_subjects)}")
    print(f"Loading - ADHD: {n_adhd}, Control: {n_control}")
    
    # Load brain scans
    data_dir = Path(data_dir)
    images = []
    labels = []
    subject_ids = []
    
    adhd_loaded = 0
    control_loaded = 0
    
    # Load ADHD subjects (limited)
    print("\nLoading ADHD subjects...")
    for subject_id in adhd_subjects:
        if adhd_loaded >= n_adhd:
            break
            
        img_path = data_dir / f"sub-{subject_id}" / f"normalized_resampled_128_sub-{subject_id}_T1_biascorr_brain.nii"
        
        if img_path.exists():
            try:
                img = nib.load(str(img_path))
                data = img.get_fdata()
                
                images.append(data)
                labels.append(1)
                subject_ids.append(subject_id)
                adhd_loaded += 1
                print(f"  [{adhd_loaded}/{n_adhd}] Loaded ADHD subject {subject_id}")
            except Exception as e:
                print(f"  Error loading {subject_id}: {e}")
    
    # Load Control subjects (limited)
    print("\nLoading Control subjects...")
    for subject_id in control_subjects:
        if control_loaded >= n_control:
            break
            
        img_path = data_dir / f"sub-{subject_id}" / f"normalized_resampled_128_sub-{subject_id}_T1_biascorr_brain.nii"
        
        if img_path.exists():
            try:
                img = nib.load(str(img_path))
                data = img.get_fdata()
                
                images.append(data)
                labels.append(0)
                subject_ids.append(subject_id)
                control_loaded += 1
                print(f"  [{control_loaded}/{n_control}] Loaded Control subject {subject_id}")
            except Exception as e:
                print(f"  Error loading {subject_id}: {e}")
    
    # Convert to numpy arrays
    X = np.array(images)
    y = np.array(labels)
    
    print(f"\n{'='*60}")
    print("Dataset Summary:")
    print(f"Total loaded: {len(X)} subjects")
    print(f"  ADHD: {np.sum(y==1)}")
    print(f"  Control: {np.sum(y==0)}")
    print(f"Shape: {X.shape}")
    print(f"Data range: [{X.min():.2f}, {X.max():.2f}]")
    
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
    
    print(f"\nSaved to: {output_file}")
    print(f"File size: {Path(output_file).stat().st_size / (1024*1024):.1f} MB")
    print("=" * 60)
    print("\nMemory-safe dataset ready for training!")
    
    return X, y, subject_ids


if __name__ == "__main__":
    X, y, ids = prepare_dataset(
        pheno_file="phenos/KKI_phenotypic.csv",
        data_dir="data_downloaded/adhd200-preprocessed/KKI",
        n_adhd=16,
        n_control=20,
        output_file="data/medium_dataset.pkl"
    )
    print("\nDataset ready!")
    print("Run: python scripts/train_simple_cnn.py")