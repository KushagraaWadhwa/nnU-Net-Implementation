"""
Comprehensive runner for nnU-Net v2 workflow:
- Preprocessing & Planning
- Training (fold 0 to 4, 2d or 3d_fullres)
- Inference (predicting on new scans)

Usage:
  python run_pipeline.py --action plan --dataset_id 001
  python run_pipeline.py --action train --dataset_id 001 --config 2d --fold 0
  python run_pipeline.py --action predict --dataset_id 001 --config 2d --input_dir inputs --output_dir outputs
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path


def ensure_env_vars():
    """Ensure nnUNet environment variables are active in the current process."""
    base_dir = Path(__file__).resolve().parent if (Path(__file__).resolve().parent / "nnUNet_raw").exists() else Path(__file__).resolve().parent.parent
    env_mappings = {
        "nnUNet_raw": str(base_dir / "nnUNet_raw"),
        "nnUNet_preprocessed": str(base_dir / "nnUNet_preprocessed"),
        "nnUNet_results": str(base_dir / "nnUNet_results"),
        # Set to 0 on Windows to prevent WinError 6 multiprocessing / semaphore crashes
        "nnUNet_n_proc_DA": "0"
    }

    for var, default_val in env_mappings.items():
        if var not in os.environ or not os.environ[var]:
            os.environ[var] = default_val
            print(f"[ENV] Set {var} = {default_val}")
        else:
            print(f"[ENV] {var} = {os.environ[var]}")


def run_command(cmd_list):
    """Run a shell / CLI command and stream output."""
    cmd_str = " ".join(cmd_list)
    print(f"\n[RUNNING]: {cmd_str}\n" + "-" * 60)
    process = subprocess.Popen(
        cmd_list,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        bufsize=1
    )
    for line in iter(process.stdout.readline, ''):
        print(line, end='', flush=True)
    process.stdout.close()
    return_code = process.wait()
    if return_code != 0:
        print(f"\n[ERROR] Command failed with return code {return_code}")
        sys.exit(return_code)
    print("\n" + "-" * 60 + "\n[DONE]")


def step_plan_and_preprocess(dataset_id: str, verify: bool = True):
    print(f"\n>>> Running nnUNetv2_plan_and_preprocess for Dataset {dataset_id}...")
    cmd = ["nnUNetv2_plan_and_preprocess", "-d", str(dataset_id)]
    if verify:
        cmd.append("--verify_dataset_integrity")
    run_command(cmd)


def step_train(dataset_id: str, configuration: str = "2d", fold: int = 0, trainer: str = "nnUNetTrainer"):
    print(f"\n>>> Running nnUNetv2_train for Dataset {dataset_id} | Config: {configuration} | Fold: {fold} | Trainer: {trainer}...")
    cmd = ["nnUNetv2_train", str(dataset_id), configuration, str(fold), "-tr", trainer]
    run_command(cmd)


def step_predict(dataset_id: str, configuration: str, input_dir: str, output_dir: str, fold: str = "0", checkpoint: str = "checkpoint_best.pth"):
    print(f"\n>>> Running nnUNetv2_predict on {input_dir} -> {output_dir} using {checkpoint}...")
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        "nnUNetv2_predict",
        "-i", str(input_dir),
        "-o", str(output_dir),
        "-d", str(dataset_id),
        "-c", configuration,
        "-f", str(fold),
        "-chk", checkpoint
    ]
    run_command(cmd)


def main():
    parser = argparse.ArgumentParser(description="nnU-Net v2 Workflow Manager")
    parser.add_argument(
        "--action",
        choices=["plan", "train", "predict"],
        required=True,
        help="Action to perform: plan, train, or predict"
    )
    parser.add_argument(
        "--dataset_id",
        type=str,
        default="001",
        help="Dataset ID (e.g., 001, 1, or 999)"
    )
    parser.add_argument(
        "--config",
        choices=["2d", "3d_fullres", "3d_lowres", "3d_cascade_fullres"],
        default="2d",
        help="nnU-Net model configuration (default: 2d)"
    )
    parser.add_argument(
        "--fold",
        type=str,
        default="0",
        help="Fold to train or use for inference (0, 1, 2, 3, 4, or 'all')"
    )
    parser.add_argument(
        "--trainer",
        type=str,
        default="nnUNetTrainer",
        help="Trainer class (default: nnUNetTrainer [1000 epochs], or e.g. nnUNetTrainer_50epochs, nnUNetTrainer_10epochs)"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="inputs",
        help="Folder containing test images for prediction"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Folder to save prediction masks"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoint_best.pth",
        help="Checkpoint file to use for prediction (default: checkpoint_best.pth)"
    )

    args = parser.parse_args()

    ensure_env_vars()

    if args.action == "plan":
        step_plan_and_preprocess(args.dataset_id)
    elif args.action == "train":
        step_train(args.dataset_id, args.config, args.fold, args.trainer)
    elif args.action == "predict":
        step_predict(args.dataset_id, args.config, args.input_dir, args.output_dir, args.fold, args.checkpoint)


if __name__ == "__main__":
    main()
