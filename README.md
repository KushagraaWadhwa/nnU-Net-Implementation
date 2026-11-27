
# nnU-Net v2: Medical Image Segmentation Using Google Colab

An end-to-end implementation of **nnU-Net v2** for automatic segmentation of hippocampal regions in 3D T1-weighted MRI scans. This project demonstrates dataset preparation, automatic fingerprinting and planning, preprocessing, model training, inference, visualization, and evaluation using Google Colab.

## Project Overview

| Parameter | Details |
|---|---|
| Framework | nnU-Net v2 |
| Platform | Google Colab |
| Dataset | Medical Segmentation Decathlon (MSD) – Task04 Hippocampus |
| Dataset ID | `4` (`Dataset004_Hippocampus`) |
| Imaging Modality | T1-weighted MRI |
| Input Format | 3D NIfTI MRI volumes |
| Segmentation Targets | Two hippocampal regions (Labels 1 and 2) |
| Configuration | `2d` |
| Fold | `0` |
| Default Training Mode | `quick_demo` (5 epochs) |

The project uses the official nnU-Net v2 workflow. Instead of manually defining the network architecture and preprocessing parameters, nnU-Net automatically fingerprints the dataset and generates experiment plans.

> **Note:** The default `quick_demo` mode uses `nnUNetTrainer_5epochs` to demonstrate the complete pipeline. Five epochs are intended for demonstration purposes and do not represent a fully converged or research-grade model.

## Project Pipeline

The implementation follows these steps:

1. **Runtime and GPU Check** – Checks Python, PyTorch, CUDA, and available GPU resources.
2. **Dependency Installation** – Installs nnU-Net v2 and required image-processing and visualization libraries.
3. **Storage Configuration** – Creates the `nnUNet_raw`, `nnUNet_preprocessed`, and `nnUNet_results` directories.
4. **Dataset Download** – Downloads and extracts the MSD Task04 Hippocampus dataset.
5. **Dataset Conversion** – Converts the original MSD dataset into the nnU-Net v2 format.
6. **Data Inspection** – Reads `dataset.json` and visualizes MRI images alongside their ground-truth masks.
7. **Fingerprinting and Preprocessing** – Performs automatic dataset fingerprinting, planning, and preprocessing.
8. **Plan Inspection** – Examines the generated fingerprint and `nnUNetPlans.json`.
9. **Model Training** – Trains the model using configuration `2d` and fold `0`.
10. **Inference** – Generates segmentation predictions for held-out validation cases.
11. **Visualization** – Compares MRI images, ground-truth masks, predictions, and overlays.
12. **Evaluation** – Calculates Dice, IoU, Precision, Recall, and Voxel Accuracy.
13. **Additional Inference** – Generates predictions and visual comparisons for additional validation cases.
14. **Output Backup** – Optionally saves important outputs and evaluation results to Google Drive.

## Getting Started

### 1. Open the Notebook

Upload `nnUNet_v2_Colab_Implementation.ipynb` to Google Colab and open it.

### 2. Enable GPU Runtime

Navigate to:

**Runtime → Change runtime type → T4 GPU**

Select an available GPU runtime. The notebook automatically checks CUDA availability.

### 3. Execute the Notebook

Run the notebook cells sequentially, from top to bottom.

The notebook automatically:
- Installs dependencies.
- Downloads the dataset.
- Converts the dataset into nnU-Net format.
- Performs preprocessing.
- Trains the model.
- Generates segmentation predictions.
- Evaluates model performance.

No separate dataset upload is required.

### 4. Select Training Mode

The notebook supports two training modes:

```python
TRAINING_MODE = "quick_demo"  # "quick_demo" or "full"
```

| Mode | Description |
|---|---|
| `quick_demo` | Uses `nnUNetTrainer_5epochs` for a short end-to-end demonstration. |
| `full` | Uses the standard nnU-Net trainer and training schedule. Requires substantially more GPU time. |

If training is interrupted, it can be resumed using nnU-Net's checkpoint continuation option (`--c`), provided the checkpoint is still available.

## Dataset Information

The project uses the **Medical Segmentation Decathlon (MSD), Task04 – Hippocampus** dataset.

Dataset download:

```text
https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar
```

The dataset contains T1-weighted MRI volumes and corresponding hippocampal segmentation masks.

### Dataset Structure

After conversion, the dataset follows the nnU-Net v2 directory convention:

```text
Dataset004_Hippocampus/
├── dataset.json
├── imagesTr/
│   ├── <case_id>_0000.nii.gz
│   └── ...
└── labelsTr/
    ├── <case_id>.nii.gz
    └── ...
```

- `imagesTr`: Contains training MRI volumes.
- `labelsTr`: Contains corresponding ground-truth segmentation masks.
- `dataset.json`: Contains dataset metadata, modality information, and label definitions.
- `_0000`: Identifies the first input channel.

### Segmentation Labels

| Label | Description |
|---|---|
| 0 | Background |
| 1 | First hippocampal region |
| 2 | Second hippocampal region |

The exact label definitions are maintained in the dataset metadata.

## nnU-Net Directory Structure

The notebook creates the following workspace:

```text
/content/nnUNet_workspace/
│
├── nnUNet_raw/
│   └── Dataset004_Hippocampus/
│
├── nnUNet_preprocessed/
│   └── Dataset004_Hippocampus/
│
└── nnUNet_results/
    └── Dataset004_Hippocampus/
```

| Directory | Purpose |
|---|---|
| `nnUNet_raw` | Stores converted source images, labels, and dataset metadata. |
| `nnUNet_preprocessed` | Stores dataset fingerprints, experiment plans, and preprocessed data. |
| `nnUNet_results` | Stores trained model checkpoints, logs, and prediction results. |

These directories are configured through the following environment variables:

- `nnUNet_raw`
- `nnUNet_preprocessed`
- `nnUNet_results`

## Model Training Configuration

The notebook trains one configuration and one fold.

| Parameter | Value |
|---|---|
| Dataset ID | 4 |
| Configuration | `2d` |
| Fold | 0 |
| Default Trainer | `nnUNetTrainer_5epochs` |
| Training Mode | `quick_demo` |
| Compute Device | CUDA (when available) |

Although the original MRI scans are 3D volumes, the selected `2d` configuration trains on individual 2D slices.

The architecture and preprocessing parameters are automatically generated by nnU-Net and stored in `nnUNetPlans.json`.

These include:

- Patch size
- Batch size
- Target spacing
- Convolution kernels
- Pooling kernels
- Preprocessing configuration

## Inference and Evaluation

After training, the notebook performs inference on a validation case selected from the fold 0 validation split in `splits_final.json`.

The prediction process uses:

- Dataset ID: `4`
- Configuration: `2d`
- Fold: `0`

The predicted segmentation is saved as a NIfTI file (`.nii.gz`).

### Evaluation Metrics

The notebook calculates the following metrics:

| Metric | Description |
|---|---|
| Dice Coefficient | Measures overlap between predicted and ground-truth foreground regions. |
| Intersection over Union (IoU) | Measures the intersection divided by the union of predicted and ground-truth regions. |
| Precision | Measures the proportion of predicted foreground voxels that are correct. |
| Recall | Measures the proportion of ground-truth foreground voxels correctly identified. |
| Voxel Accuracy | Measures the proportion of correctly classified voxels. |

Dice is calculated separately for each foreground label, with background excluded from the mean foreground Dice.

### Visualization

The notebook generates visual comparisons of:

1. Original MRI image.
2. Ground-truth segmentation mask.
3. Predicted segmentation mask.
4. MRI with predicted segmentation overlay.

These visualizations help assess how accurately the model identifies the hippocampal regions.

> **Important:** Evaluation results from the five-epoch demonstration should not be interpreted as benchmark performance. A fully trained model requires the standard training schedule and appropriate validation.

## Generated Outputs

Important outputs generated during execution include:

| Output | Description |
|---|---|
| `dataset_fingerprint.json` | Dataset properties extracted during fingerprinting. |
| `nnUNetPlans.json` | Automatically generated experiment plans and configuration details. |
| `checkpoint_final.pth` / `checkpoint_final.safetensors` | Final trained model checkpoint, depending on the checkpoint format. |
| `progress.png` | Training progress visualization, when generated. |
| `validation/summary.json` | Validation summary, when generated. |
| `.nii.gz` prediction files | Predicted segmentation masks. |
| Visualization plots | MRI, ground truth, prediction, and overlay comparisons. |
| `evaluation.json` | Evaluation metrics saved by the optional backup section. |

## Google Drive Backup

The notebook optionally mounts Google Drive and saves selected outputs to:

```text
MyDrive/
└── nnUNet_Colab_Demo/
```

The backup includes:

- Dataset fingerprint.
- Generated experiment plans.
- Prediction file.
- Evaluation JSON record.

Google Colab's `/content` directory is temporary. Important outputs should be backed up before the runtime disconnects or resets.

## Dependencies

The notebook installs and uses the following libraries:

- `nnunetv2`
- `nibabel`
- `SimpleITK`
- `matplotlib`
- `numpy`
- `torch`

It also uses Python standard-library modules:

- `os`
- `sys`
- `platform`
- `subprocess`
- `json`
- `shutil`
- `glob`
- `time`

## Troubleshooting

| Issue | Possible Solution |
|---|---|
| CUDA unavailable | Check that a GPU runtime is enabled in Google Colab. |
| Training interrupted | Reconnect the runtime and resume using the `--c` checkpoint continuation option, if the checkpoint is available. |
| Missing checkpoint | Verify that training completed successfully. |
| Inference failure | Verify the dataset ID, configuration, fold, and trainer. |
| Runtime reset | Restore the workspace from a saved backup or rerun setup and preprocessing. |
| Insufficient GPU time | Use `quick_demo` for demonstration purposes. |

## References

1. [nnU-Net Official GitHub Repository](https://github.com/MIC-DKFZ/nnUNet)
2. [nnU-Net v2 Dataset Format](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/reference/dataset-format.md)
3. [nnU-Net Planning and Preprocessing](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/how-to/plan-and-preprocess.md)
4. [nnU-Net Training Guide](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/how-to/train-models.md)
5. [nnU-Net Inference Guide](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/how-to/run-inference.md)
6. [Medical Segmentation Decathlon](http://medicaldecathlon.com/)
7. [MSD Task04 Hippocampus Dataset](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar)
