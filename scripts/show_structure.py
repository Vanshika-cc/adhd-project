"""
Display current project structure and expected structure
"""

import os
from pathlib import Path

def show_tree(directory, prefix="", max_depth=4, current_depth=0, max_files=5):
    """Display directory tree structure"""
    
    if current_depth >= max_depth:
        return
    
    try:
        items = sorted(os.listdir(directory))
    except PermissionError:
        return
    
    # Separate directories and files
    dirs = [item for item in items if os.path.isdir(os.path.join(directory, item))]
    files = [item for item in items if os.path.isfile(os.path.join(directory, item))]
    
    # Show directories first
    for i, item in enumerate(dirs):
        is_last_dir = (i == len(dirs) - 1) and len(files) == 0
        current = "└── " if is_last_dir else "├── "
        print(f"{prefix}{current}{item}/")
        
        extension = "    " if is_last_dir else "│   "
        item_path = os.path.join(directory, item)
        show_tree(item_path, prefix + extension, max_depth, current_depth + 1, max_files)
    
    # Show files (limited to max_files)
    file_count = len(files)
    files_to_show = files[:max_files] if file_count > max_files else files
    
    for i, item in enumerate(files_to_show):
        is_last = (i == len(files_to_show) - 1) and (file_count <= max_files)
        current = "└── " if is_last else "├── "
        
        # Show file size
        file_path = os.path.join(directory, item)
        try:
            size = os.path.getsize(file_path)
            if size > 1024*1024*1024:  # GB
                size_str = f"{size/(1024**3):.2f} GB"
            elif size > 1024*1024:  # MB
                size_str = f"{size/(1024**2):.2f} MB"
            elif size > 1024:  # KB
                size_str = f"{size/1024:.2f} KB"
            else:
                size_str = f"{size} bytes"
            
            print(f"{prefix}{current}{item} ({size_str})")
        except:
            print(f"{prefix}{current}{item}")
    
    # Show if there are more files
    if file_count > max_files:
        print(f"{prefix}└── ... and {file_count - max_files} more files")


def show_current_structure():
    """Show current project structure"""
    
    print("="*70)
    print("CURRENT PROJECT STRUCTURE")
    print("="*70)
    print("\nadhd_project/")
    show_tree(".", max_depth=3)
    
    print("\n")


def show_expected_structure():
    """Show expected structure after data download"""
    
    print("="*70)
    print("EXPECTED STRUCTURE AFTER DATA DOWNLOAD")
    print("="*70)
    
    structure = """
adhd_project/
├── manifest_selected.csv          (200 subjects)
├── manifest_50.csv                (50 subjects - for quick testing)
├── requirements.txt               (Python dependencies)
│
├── scripts/
│   ├── make_manifest.py          (Create subject manifests)
│   ├── check_data.py             (Verify data is downloaded correctly)
│   ├── train_3d_cnn.py           (Train 3D CNN model)
│   ├── train_cnn_lstm.py         (Train CNN+LSTM model)
│   ├── download_adhd200.py       (Download data script)
│   └── ensemble_predict.py       (Combine models for max accuracy)
│
├── phenos/
│   ├── KKI_phenotypic.csv        (Subject info - KKI site)
│   ├── NYU_phenotypic.csv        (Subject info - NYU site)
│   └── NeuroIMAGE_phenotypic.csv (Subject info - NeuroIMAGE site)
│
├── data_downloaded/              ⭐ MRI DATA GOES HERE (22GB)
│   ├── KKI/                      (Kennedy Krieger Institute)
│   │   ├── 2014113/
│   │   │   └── func/
│   │   │       └── rest_pp.nii.gz  (fMRI scan - 4D volume)
│   │   ├── 2026113/
│   │   │   └── func/
│   │   │       └── rest_pp.nii.gz
│   │   └── ... (more subjects)
│   │
│   ├── NYU/                      (New York University)
│   │   ├── 1000804/
│   │   │   └── func/
│   │   │       └── rest_pp.nii.gz
│   │   ├── 1023964/
│   │   │   └── func/
│   │   │       └── rest_pp.nii.gz
│   │   └── ... (more subjects)
│   │
│   ├── NeuroIMAGE/              (NeuroIMAGE site)
│   │   ├── 1017176/
│   │   │   └── func/
│   │   │       └── rest_pp.nii.gz
│   │   └── ... (more subjects)
│   │
│   ├── OHSU/                    (Oregon Health & Science)
│   ├── Peking_1/                (Peking University)
│   └── Pittsburgh/              (University of Pittsburgh)
│
├── checkpoints/                 (Saved trained models)
│   ├── adhd_model_fold1_best.h5
│   ├── adhd_model_fold2_best.h5
│   ├── adhd_model_fold3_best.h5
│   ├── adhd_model_fold4_best.h5
│   ├── adhd_model_fold5_best.h5
│   └── adhd_best_model_final.h5  (Best model overall)
│
├── results/                     (Plots, metrics, analysis)
│   ├── training_history.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── feature_importance.png
│
├── logs/                        (Training logs)
│   └── training_log.txt
│
└── venv/                        (Python virtual environment)
    ├── Lib/
    ├── Scripts/
    └── ... (Python packages)
"""
    
    print(structure)


def check_data_status():
    """Check what data is currently available"""
    
    print("="*70)
    print("DATA STATUS CHECK")
    print("="*70)
    
    checks = {
        "Manifests": [
            ("manifest_selected.csv", "200 subjects list"),
            ("manifest_50.csv", "50 subjects list (for quick testing)")
        ],
        "Phenotypic Data": [
            ("phenos/KKI_phenotypic.csv", "KKI subject info"),
            ("phenos/NYU_phenotypic.csv", "NYU subject info"),
            ("phenos/NeuroIMAGE_phenotypic.csv", "NeuroIMAGE subject info")
        ],
        "Scripts": [
            ("scripts/make_manifest.py", "Manifest creation"),
            ("scripts/check_data.py", "Data verification"),
            ("scripts/train_3d_cnn.py", "3D CNN training"),
            ("scripts/train_cnn_lstm.py", "CNN+LSTM training")
        ],
        "MRI Data": [
            ("data_downloaded/", "MRI scan files (~22GB)"),
        ],
        "Dependencies": [
            ("requirements.txt", "Python packages list"),
            ("venv/", "Virtual environment")
        ]
    }
    
    for category, items in checks.items():
        print(f"\n{category}:")
        print("-" * 50)
        
        for path, description in items:
            if os.path.exists(path):
                if os.path.isdir(path):
                    # Count items in directory
                    try:
                        item_count = len(os.listdir(path))
                        print(f"  ✅ {path} ({item_count} items) - {description}")
                    except:
                        print(f"  ✅ {path} - {description}")
                else:
                    # Show file size
                    size = os.path.getsize(path)
                    if size > 1024*1024:
                        size_str = f"{size/(1024**2):.2f} MB"
                    elif size > 1024:
                        size_str = f"{size/1024:.2f} KB"
                    else:
                        size_str = f"{size} bytes"
                    print(f"  ✅ {path} ({size_str}) - {description}")
            else:
                print(f"  ❌ {path} - MISSING - {description}")


def show_mri_file_info():
    """Show info about MRI file types"""
    
    print("\n" + "="*70)
    print("ABOUT MRI FILES")
    print("="*70)
    
    info = """
📁 File Format: .nii.gz (NIfTI format, compressed)
   - Standard neuroimaging format
   - Contains 4D data: (x, y, z, time)
   - Typically 50-150 MB per subject

🧠 What's inside a .nii.gz file:
   - 3D brain volume at each time point
   - Usually 40-60 spatial dimensions per axis
   - 100-200 time points (volumes over time)
   - Example shape: (64, 64, 40, 180)
     → 64x64x40 voxels, 180 time points

📊 Preprocessed data includes:
   ✅ Motion correction
   ✅ Slice timing correction  
   ✅ Spatial normalization
   ✅ Temporal filtering
   → Ready for machine learning!

💾 Storage per site:
   - KKI: ~22 subjects → ~1-2 GB
   - NYU: ~216 subjects → ~10-12 GB  
   - NeuroIMAGE: ~47 subjects → ~2-3 GB
   - Total all sites: ~22 GB
"""
    
    print(info)


if __name__ == "__main__":
    
    print("\n" + "🧠 ADHD CLASSIFICATION PROJECT - STRUCTURE OVERVIEW 🧠\n")
    
    # Show current structure
    show_current_structure()
    
    # Show expected structure
    show_expected_structure()
    
    # Check what we have
    check_data_status()
    
    # MRI file info
    show_mri_file_info()
    
    print("\n" + "="*70)
    print("NEXT STEPS:")
    print("="*70)
    print("""
1. ✅ You have manifests created (manifest_50.csv & manifest_selected.csv)
2. ❌ Need to download MRI data to data_downloaded/
3. ⏳ After download, verify with: python scripts/check_data.py
4. 🚀 Then train with: python scripts/train_3d_cnn.py

DOWNLOAD OPTIONS:
A) Kaggle (recommended): kaggle datasets download -d madhucharan/adhd-200
B) Script method: python scripts/download_adhd200.py
C) Manual download from: http://preprocessed-connectomes-project.org/adhd200/
    """)