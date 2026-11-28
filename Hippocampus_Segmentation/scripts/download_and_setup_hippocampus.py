import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

base_dir = Path(__file__).resolve().parent if (Path(__file__).resolve().parent / "nnUNet_raw").exists() else Path(__file__).resolve().parent.parent

# Ensure nnUNet env vars are active in current process
os.environ["nnUNet_raw"] = str(base_dir / "nnUNet_raw")
os.environ["nnUNet_preprocessed"] = str(base_dir / "nnUNet_preprocessed")
os.environ["nnUNet_results"] = str(base_dir / "nnUNet_results")


def main():
    from nnunetv2.dataset_conversion.convert_MSD_dataset import convert_msd_dataset

    tar_path = base_dir / "Task04_Hippocampus.tar"
    extracted_dir = base_dir / "Task04_Hippocampus"
    target_dir = base_dir / "nnUNet_raw" / "Dataset004_Hippocampus"

    # Remove partially created target directory if it exists
    if target_dir.exists():
        print(f"Cleaning up existing {target_dir}...")
        shutil.rmtree(str(target_dir))

    # 1. Download
    if not tar_path.exists() and not extracted_dir.exists():
        url = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar"
        print(f"[1/3] Downloading Task04_Hippocampus (~28 MB) from {url}...")
        urllib.request.urlretrieve(url, str(tar_path))
        print("[1/3] Download complete!")
    else:
        print("[1/3] Archive or extracted folder already present, skipping download.")

    # 2. Extract
    if not extracted_dir.exists():
        print("[2/3] Extracting archive...")
        with tarfile.open(str(tar_path), "r") as tar:
            tar.extractall(str(base_dir))
        print("[2/3] Extraction complete!")
    else:
        print("[2/3] Directory already extracted.")

    # 3. Convert to nnU-Net v2 format
    print("[3/3] Converting to nnU-Net v2 format in nnUNet_raw/Dataset004_Hippocampus...")
    convert_msd_dataset(str(extracted_dir), overwrite_target_id=4, num_processes=4)
    print("\n[SUCCESS] Dataset004_Hippocampus is ready in nnUNet_raw!")

    # Clean up temporary tar file
    if tar_path.exists():
        os.remove(str(tar_path))
        print("Cleaned up temporary .tar archive.")


if __name__ == "__main__":
    main()
