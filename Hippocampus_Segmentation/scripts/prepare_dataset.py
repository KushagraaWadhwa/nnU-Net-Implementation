"""
Helper script to generate dataset.json and validate case formatting for nnU-Net v2.
Run this script after placing your images in imagesTr, labelsTr (and optionally imagesTs).
"""

import os
import re
import json
import argparse
from pathlib import Path


def generate_dataset_metadata(
    dataset_dir: str,
    channel_names: dict = None,
    labels: dict = None,
    file_ending: str = ".nii.gz",
    dataset_name: str = "CustomData",
    reference: str = "None",
    release: str = "1.0",
    description: str = "Dataset for nnU-Net v2 segmentation"
):
    dataset_path = Path(dataset_dir)
    images_tr_path = dataset_path / "imagesTr"
    labels_tr_path = dataset_path / "labelsTr"
    images_ts_path = dataset_path / "imagesTs"

    if not images_tr_path.exists() or not labels_tr_path.exists():
        raise FileNotFoundError(
            f"Expected 'imagesTr' and 'labelsTr' folders inside {dataset_dir}"
        )

    # Defaults
    if channel_names is None:
        # Default single channel
        channel_names = {"0": "channel_0"}
    
    if labels is None:
        # Default binary segmentation
        labels = {
            "background": 0,
            "target": 1
        }

    # Find training cases
    image_files = [f.name for f in images_tr_path.iterdir() if f.name.endswith(file_ending)]
    label_files = [f.name for f in labels_tr_path.iterdir() if f.name.endswith(file_ending)]

    # Parse case identifiers from imagesTr (e.g., case_001_0000.nii.gz -> case_001)
    case_pattern = re.compile(rf"^(.*)_([0-9]{{4}}){re.escape(file_ending)}$")
    found_cases = set()
    invalid_image_names = []

    for img in image_files:
        match = case_pattern.match(img)
        if match:
            found_cases.add(match.group(1))
        else:
            invalid_image_names.append(img)

    if invalid_image_names:
        print(f"[WARNING] The following files in imagesTr do NOT match the _0000{file_ending} format:")
        for inv in invalid_image_names[:5]:
            print(f"  - {inv}")
        print("nnU-Net requires channel identifier (e.g. case01_0000.nii.gz) for all images.")

    # Check labelsTr (e.g., case_001.nii.gz)
    expected_labels = {f"{c}{file_ending}" for c in found_cases}
    actual_labels = set(label_files)
    missing_labels = expected_labels - actual_labels

    if missing_labels:
        print(f"[WARNING] {len(missing_labels)} case(s) found in imagesTr have missing labels in labelsTr:")
        for m in list(missing_labels)[:5]:
            print(f"  - {m}")

    num_training = len(found_cases)

    dataset_json_data = {
        "channel_names": {str(k): v for k, v in channel_names.items()},
        "labels": labels,
        "numTraining": num_training,
        "file_ending": file_ending,
        "name": dataset_name,
        "reference": reference,
        "release": release,
        "description": description
    }

    out_json_path = dataset_path / "dataset.json"
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(dataset_json_data, f, indent=4)

    print(f"\n[SUCCESS] Generated dataset.json at: {out_json_path}")
    print(f"  - Cases detected: {num_training}")
    print(f"  - Channels: {channel_names}")
    print(f"  - Labels: {labels}")
    print(f"  - File ending: {file_ending}")

    return dataset_json_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate dataset.json for nnU-Net v2")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="nnUNet_raw/Dataset001_CustomData",
        help="Path to the dataset directory inside nnUNet_raw"
    )
    parser.add_argument(
        "--file_ending",
        type=str,
        default=".nii.gz",
        help="Image file extension (e.g. .nii.gz, .png, .mha)"
    )
    parser.add_argument(
        "--channel_name",
        type=str,
        default="modality_0",
        help="Name of the primary channel/modality (e.g., CT, MRI_T1, RGB)"
    )
    parser.add_argument(
        "--target_label",
        type=str,
        default="lesion",
        help="Name of the foreground target class"
    )

    args = parser.parse_args()

    channels = {"0": args.channel_name}
    labels = {"background": 0, args.target_label: 1}

    generate_dataset_metadata(
        dataset_dir=args.dataset_dir,
        channel_names=channels,
        labels=labels,
        file_ending=args.file_ending
    )
