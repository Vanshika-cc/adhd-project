import os
from pathlib import Path
import pandas as pd

# Remove nibabel import - not needed for verification

def verify_structural_mri_data(base_path="data_downloaded/adhd200-preprocessed", 
                               manifest_path="phenos/KKI_phenotypic.csv"):
    """
    Verify structural MRI data availability and match with manifest.
    """
    print("🧠 ADHD STRUCTURAL MRI DATA VERIFICATION")
    print("=" * 70)
    
    base = Path(base_path)
    
    # Load manifest
    if not Path(manifest_path).exists():
        print(f"❌ Manifest not found: {manifest_path}")
        return
    
    manifest = pd.read_csv(manifest_path)
    print(f"\n📋 Manifest has {len(manifest)} subjects")
    
    # Scan for .nii files
    print(f"\n🔍 SCANNING FOR STRUCTURAL MRI FILES")
    print("=" * 70)
    
    sites = {}
    total_files = 0
    
    for site_dir in base.iterdir():
        if not site_dir.is_dir():
            continue
        
        site_name = site_dir.name
        nii_files = list(site_dir.rglob("*.nii"))
        subject_dirs = [d for d in site_dir.iterdir() if d.is_dir()]
        
        sites[site_name] = {
            'subjects': len(subject_dirs),
            'nii_files': len(nii_files)
        }
        total_files += len(nii_files)
        
        print(f"📁 {site_name}: {len(subject_dirs)} subjects, {len(nii_files)} .nii files")
    
    print(f"\n📊 Total: {total_files} .nii files across all sites")
    
    # Check image types
    print(f"\n🔍 IMAGE TYPES AVAILABLE")
    print("=" * 70)
    
    first_site = list(sites.keys())[0]
    first_site_path = base / first_site
    first_subject = [d for d in first_site_path.iterdir() if d.is_dir()][0]
    
    print(f"Sample from: {first_subject.name}")
    for file in sorted(first_subject.glob("*.nii")):
        size_mb = file.stat().st_size / (1024 * 1024)
        print(f"   ✓ {file.name} ({size_mb:.1f} MB)")
    
    # Match with manifest
    print(f"\n🔍 MATCHING MANIFEST TO DATA")
    print("=" * 70)
    
    found = 0
    missing = []
    
    for _, row in manifest.iterrows():
        subject_id = row['ScanDir ID']
        site = "KKI"  # This phenotypic file is only for KKI site
        
        # Try to find subject folder
        if site == "NeuroIMAGE":
            subject_folder = f"sub-{int(float(subject_id))}"
        else:
            subject_folder = f"sub-{int(float(subject_id))}" if '.' in str(subject_id) else f"sub-{subject_id}"
        
        subject_path = base / site / subject_folder
        
        if subject_path.exists():
            nii_files = list(subject_path.glob("*.nii"))
            if nii_files:
                found += 1
            else:
                missing.append((subject_id, site, "folder exists but no .nii files"))
        else:
            missing.append((subject_id, site, "subject folder not found"))
    
    print(f"✅ Found: {found}/{len(manifest)} subjects ({100*found/len(manifest):.1f}%)")
    
    if missing:
        print(f"\n❌ Missing {len(missing)} subjects:")
        for subj_id, site, reason in missing[:5]:
            print(f"   - {subj_id} ({site}): {reason}")
        if len(missing) > 5:
            print(f"   ... and {len(missing) - 5} more")
    
    # Recommendations
    print(f"\n" + "=" * 70)
    print("💡 RECOMMENDATIONS")
    print("=" * 70)
    
    if found >= len(manifest) * 0.9:
        print("✅ EXCELLENT - Over 90% data coverage")
        print("   Ready to proceed with model training!")
    elif found >= len(manifest) * 0.7:
        print("✅ GOOD - Over 70% data coverage")
        print("   Sufficient for training. Consider updating manifest to include only available subjects.")
    elif found >= len(manifest) * 0.5:
        print("⚠️  MODERATE - 50-70% data coverage")
        print("   Usable but may want to download more data or adjust manifest.")
    else:
        print("❌ LOW COVERAGE - Less than 50%")
        print("   Options:")
        print("   1. Update manifest to match available data")
        print("   2. Download additional subjects")

if __name__ == "__main__":
    verify_structural_mri_data()