#!/usr/bin/env python3
"""
=============================================================================
nnU-Net v2 Quick Demo Showcase
=============================================================================
A self-contained, single-script demonstration for nnU-Net v2 on the Hippocampus
dataset (Dataset004_Hippocampus).

What this script does:
  1. Configures environment and hardware (CUDA / GPU detection).
  2. Selects a validation scan with ground truth available.
  3. Runs 3D full-resolution nnU-Net prediction using the trained model.
  4. Calculates Dice score & volume metrics against ground truth.
  5. Generates a 4-panel visual figure (MRI, Ground Truth, Prediction, Overlay)
     and saves it as 'quick_demo_showcase.png'.
  6. Prints an executive summary table.

Usage:
  .\\venv\\Scripts\\python.exe quick_demo.py
  (or: python quick_demo.py)
=============================================================================
"""

import multiprocessing
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

def find_project_root() -> Path:
    """Finds the root repository folder containing venv and nnUNet_results."""
    curr = Path(__file__).resolve().parent
    for candidate in [curr, curr.parent, curr.parent.parent]:
        if (candidate / "venv").exists() or (candidate / "nnUNet_results").exists():
            return candidate
    return curr

PROJECT_ROOT = find_project_root()
VENV_PYTHON = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"

# If invoked from an external Python (like system python3), immediately switch to venv
if VENV_PYTHON.exists() and Path(sys.executable).resolve() != VENV_PYTHON.resolve():
    import subprocess
    sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve())] + sys.argv[1:]))

# Configure environment variables immediately before torch/nnunet imports
os.environ["nnUNet_raw"] = str(PROJECT_ROOT / "nnUNet_raw")
os.environ["nnUNet_preprocessed"] = str(PROJECT_ROOT / "nnUNet_preprocessed")
os.environ["nnUNet_results"] = str(PROJECT_ROOT / "nnUNet_results")
os.environ["nnUNet_n_proc_DA"] = "0"


def compute_dice(pred, gt, label_id: int) -> float:
    """Computes Dice similarity coefficient for a given label."""
    import numpy as np
    p = pred == label_id
    g = gt == label_id
    denom = int(p.sum()) + int(g.sum())
    if denom == 0:
        return 1.0 if int(p.sum()) == int(g.sum()) else 0.0
    return float(2.0 * np.logical_and(p, g).sum() / denom)


def run_demo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np
    import torch

    print("=" * 70)
    print("               nnU-Net v2 Quick Demo Showcase")
    print("=" * 70)

    # 1. Hardware & Model Check
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU Mode"
    print(f"[*] Execution Device : {gpu_name} (device={device})")

    checkpoint_path = (
        PROJECT_ROOT
        / "nnUNet_results"
        / "Dataset004_Hippocampus"
        / "nnUNetTrainer__nnUNetPlans__3d_fullres"
        / "fold_0"
        / "checkpoint_best.pth"
    )

    if not checkpoint_path.exists():
        print(f"[ERROR] Checkpoint not found at: {checkpoint_path}")
        return

    print(f"[*] Trained Model    : 3D Full Resolution (Fold 0, checkpoint_best.pth)")

    # 2. Select Sample Scan (held-out validation case with ground truth)
    val_sample_img = PROJECT_ROOT / "viva_validation_inputs" / "hippocampus_017_0000.nii.gz"
    val_sample_gt = PROJECT_ROOT / "nnUNet_raw" / "Dataset004_Hippocampus" / "labelsTr" / "hippocampus_017.nii.gz"

    if not val_sample_img.exists():
        candidates = list((PROJECT_ROOT / "nnUNet_raw" / "Dataset004_Hippocampus" / "imagesTs").glob("*_0000.nii.gz"))
        if not candidates:
            print("[ERROR] No MRI scans found to predict.")
            return
        val_sample_img = candidates[0]
        val_sample_gt = None

    case_id = val_sample_img.name.replace("_0000.nii.gz", "")
    print(f"[*] Selected Sample  : {case_id}")
    print(f"[*] MRI Input File   : {val_sample_img.name}")

    # 3. Create Temp Work Directory for isolated inference
    temp_dir = Path(tempfile.mkdtemp(prefix="nnunet_demo_"))
    temp_in = temp_dir / "input"
    temp_out = temp_dir / "output"
    temp_in.mkdir(parents=True, exist_ok=True)
    temp_out.mkdir(parents=True, exist_ok=True)

    shutil.copy2(val_sample_img, temp_in / val_sample_img.name)

    # 4. Run nnU-Net Inference with single worker on Windows to conserve memory
    print(f"[*] Running 3D inference with nnUNetv2_predict...")
    start_time = time.time()

    from nnunetv2.inference.predict_from_raw_data import predict_entry_point

    sys.argv = [
        "nnUNetv2_predict",
        "-i", str(temp_in),
        "-o", str(temp_out),
        "-d", "004",
        "-c", "3d_fullres",
        "-f", "0",
        "-chk", "checkpoint_best.pth",
        "-device", device,
        "-npp", "1",
        "-nps", "1",
    ]

    try:
        predict_entry_point()
    except SystemExit:
        pass
    except Exception as e:
        print(f"[ERROR] Inference error: {e}")
        shutil.rmtree(temp_dir, ignore_errors=True)
        return

    infer_time = time.time() - start_time
    pred_file = temp_out / f"{case_id}.nii.gz"

    if not pred_file.exists():
        print("[ERROR] Prediction file was not generated.")
        shutil.rmtree(temp_dir, ignore_errors=True)
        return

    # 5. Load Data & Compute Metrics
    img_data = np.asanyarray(nib.load(str(val_sample_img)).dataobj).astype(np.float32)
    pred_data = np.asanyarray(nib.load(str(pred_file)).dataobj).astype(np.int16)
    gt_data = None
    if val_sample_gt and val_sample_gt.exists():
        gt_data = np.asanyarray(nib.load(str(val_sample_gt)).dataobj).astype(np.int16)

    # Calculate voxel counts
    ant_count = int((pred_data == 1).sum())
    post_count = int((pred_data == 2).sum())

    # Calculate Dice scores if ground truth available
    dice_ant, dice_post, dice_mean = None, None, None
    if gt_data is not None:
        dice_ant = compute_dice(pred_data, gt_data, 1)
        dice_post = compute_dice(pred_data, gt_data, 2)
        dice_mean = (dice_ant + dice_post) / 2.0

    # 6. Generate 4-Panel Visualization
    print("[*] Generating presentation figure...")
    slice_idx = int(np.argmax((pred_data > 0).sum(axis=(0, 1))))

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), facecolor="#181818")
    for ax in axes:
        ax.set_facecolor("#181818")
        ax.axis("off")

    # Panel 1: Original MRI
    axes[0].imshow(img_data[:, :, slice_idx], cmap="gray", origin="lower")
    axes[0].set_title("1. Original T1 MRI", color="white", fontsize=12, fontweight="bold", pad=8)

    # Panel 2: Ground Truth
    if gt_data is not None:
        axes[1].imshow(gt_data[:, :, slice_idx], cmap="viridis", origin="lower", vmin=0, vmax=2)
        axes[1].set_title("2. Ground Truth Mask", color="white", fontsize=12, fontweight="bold", pad=8)
    else:
        axes[1].imshow(img_data[:, :, slice_idx], cmap="bone", origin="lower")
        axes[1].set_title("2. Reference", color="white", fontsize=12, fontweight="bold", pad=8)

    # Panel 3: Prediction Mask
    axes[2].imshow(pred_data[:, :, slice_idx], cmap="viridis", origin="lower", vmin=0, vmax=2)
    axes[2].set_title("3. nnU-Net Prediction", color="white", fontsize=12, fontweight="bold", pad=8)

    # Panel 4: Overlay on MRI
    axes[3].imshow(img_data[:, :, slice_idx], cmap="gray", origin="lower")
    masked_pred = np.ma.masked_where(pred_data[:, :, slice_idx] == 0, pred_data[:, :, slice_idx])
    axes[3].imshow(masked_pred, cmap="autumn", alpha=0.65, origin="lower")
    axes[3].set_title("4. Segmentation Overlay", color="white", fontsize=12, fontweight="bold", pad=8)

    fig.suptitle(
        f"nnU-Net v2 3D Showcase | Case: {case_id} (Axial Slice {slice_idx}) | Inference: {infer_time:.2f}s",
        color="white",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()

    out_figure_path = PROJECT_ROOT / "quick_demo_showcase.png"
    plt.savefig(out_figure_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    # Also update showcase folder if present
    showcase_fig = PROJECT_ROOT / "pipeline_showcase" / "4_output_and_evaluation" / "quick_demo_showcase.png"
    if showcase_fig.parent.exists():
        shutil.copy2(out_figure_path, showcase_fig)
    plt.close()

    # Save output mask permanently
    permanent_out = PROJECT_ROOT / "outputs"
    permanent_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pred_file, permanent_out / pred_file.name)
    shutil.rmtree(temp_dir, ignore_errors=True)

    # 7. Print Executive Summary Table
    print("\n" + "=" * 70)
    print("                      DEMO EXECUTION RESULTS")
    print("=" * 70)
    print(f" Case ID                     : {case_id}")
    print(f" MRI Volume Dimensions       : {img_data.shape} voxels")
    print(f" Total Inference Time        : {infer_time:.2f} seconds")
    print(f" Anterior Hippocampus (L1)   : {ant_count:,} voxels")
    print(f" Posterior Hippocampus (L2)  : {post_count:,} voxels")
    if dice_mean is not None:
        print("-" * 70)
        print(f" Dice Score - Anterior (L1)  : {dice_ant:.4f} ({dice_ant*100:.2f}%)")
        print(f" Dice Score - Posterior (L2) : {dice_post:.4f} ({dice_post*100:.2f}%)")
        print(f" Mean Foreground Dice Score  : {dice_mean:.4f} ({dice_mean*100:.2f}%)")
    print("=" * 70)
    print(f"[✔] Visualization saved to   : {out_figure_path.name}")
    print(f"[✔] Predicted NIfTI saved to : outputs/{pred_file.name}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    run_demo()

