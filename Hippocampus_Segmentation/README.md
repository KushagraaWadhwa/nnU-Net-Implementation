# 🧠 nnU-Net v2 3D Hippocampus Segmentation

An automated, self-configuring medical image segmentation pipeline utilizing **nnU-Net v2** on **Medical Segmentation Decathlon Task04 (Hippocampus)**.

---

## 📁 Repository Structure

```
Hippocampus_Segmentation/
├── quick_demo.py              # 🚀 15-second one-command live showcase script
├── quick_demo_showcase.png    # 🖼️ High-resolution 4-panel visual segmentation result
│
├── notebooks/                 # 📓 Jupyter Notebooks for experimentation & cloud runs
│   ├── nnUNet_pipeline.ipynb  # Interactive local Windows step-by-step pipeline
│   └── nnUNet_v2_Colab_Implementation.ipynb # Executed Google Colab demonstration with metrics
│
├── pipeline_showcase/         # ⭐ Curated 4-stage presentation walkthrough
│   ├── 1_input_data/          # Raw 3D T1 MRI scan & radiologist ground truth labels
│   ├── 2_preprocessing_and_planning/ # Extracted dataset fingerprint & auto-generated architecture plans
│   ├── 3_model_and_training/  # Trained 3D U-Net checkpoint, loss curves & network specs
│   └── 4_output_and_evaluation/ # Predicted segmentations & visual evidence
│
├── scripts/                   # ⚙️ Pipeline Scripts
│   ├── download_and_setup_hippocampus.py # MSD archive downloader & converter
│   ├── prepare_dataset.py     # Custom dataset validator & metadata generator
│   └── run_pipeline.py        # CLI workflow runner (plan, train, predict)
│
├── requirements.txt           # Pinned dependencies
└── README.md                  # This file
```

---

## 🚀 1. Quick Demo Showcase (`quick_demo.py`)

A single, self-contained Python script to demonstrate the entire deep learning workflow in **~15 seconds** without waiting for long training runs:

```powershell
python quick_demo.py
```

### What It Does:
1. **Hardware Detection:** Automatically detects CUDA GPU (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`).
2. **Loads Validation Sample:** Loads a held-out patient scan (`hippocampus_017_0000.nii.gz`) and corresponding ground truth.
3. **Runs 3D U-Net Prediction:** Executes `nnUNetv2_predict` using the trained 3D model checkpoint (`checkpoint_best.pth`).
4. **Calculates Evaluation Metrics:** Computes per-class Dice scores, foreground mean Dice, and voxel statistics.
5. **Generates Visual Evidence:** Produces [quick_demo_showcase.png](quick_demo_showcase.png) showing:
   - **Panel 1:** Original T1-weighted MRI Scan
   - **Panel 2:** Ground Truth Segmentation Mask
   - **Panel 3:** nnU-Net Model Prediction
   - **Panel 4:** Semi-transparent Overlay on MRI

### Performance Results (Held-out Case 017):
- **Anterior Hippocampus (Label 1) Dice:** **92.80%**
- **Posterior Hippocampus (Label 2) Dice:** **91.69%**
- **Mean Foreground Dice:** **92.25%**
- **Overall Voxel Accuracy:** **98.78%**
- **Inference Latency:** **~14.6 seconds**

---

## 📓 2. Interactive Notebooks (`notebooks/`)

This directory provides two ready-to-run Jupyter notebooks depending on your execution environment:

| Notebook | Environment | Status | Description |
| :--- | :--- | :--- | :--- |
| **`nnUNet_pipeline.ipynb`** | Local Workstation (Windows) | Interactive starter template | Clean 6-stage local execution template with Windows multiprocessing safeguards (`nnUNet_n_proc_DA = 0`). Trains `3d_fullres` on local GPU. |
| **`nnUNet_v2_Colab_Implementation.ipynb`** | Google Colab (Linux / T4 GPU) | **Fully executed** with charts & logs | End-to-end cloud demonstration from raw download to evaluation. Demonstrates `nnUNetTrainer_5epochs` mode with complete quantitative metrics and orthogonal slice plots. |

---

## 🔬 3. Four-Stage Pipeline Walkthrough (`pipeline_showcase/`)

For presentations and viva walk-throughs, the core artifacts are organized sequentially:

1. **`1_input_data/`**: Shows the raw volumetric T1 MRI (`sample_mri_hippocampus_017.nii.gz`), radiologist ground-truth labels, and `dataset.json`.
2. **`2_preprocessing_and_planning/`**: Shows `dataset_fingerprint.json` (intensity percentiles, isotropic $1.0\text{ mm}^3$ spacing) and `nnUNetPlans.json` (auto-configured 4-stage 3D architecture, patch size `[40, 56, 40]`, batch size 9).
3. **`3_model_and_training/`**: Contains `checkpoint_best.pth` (17.89M learned parameters at peak validation performance), `progress.png` (training loss and validation pseudo-Dice curve), and network architecture specifications.
4. **`4_output_and_evaluation/`**: Contains the exported 3D segmentation mask (`predicted_segmentation_hippocampus_017.nii.gz`) and high-resolution comparison plots.

---

## 🛠️ 4. Pipeline Scripts (`scripts/`)

- **`download_and_setup_hippocampus.py`**: Downloads the Medical Segmentation Decathlon Task04 dataset from AWS S3 and converts it into nnU-Net v2 layout.
- **`prepare_dataset.py`**: Utility to validate custom medical cases and generate `dataset.json` metadata.
- **`run_pipeline.py`**: CLI runner to execute preprocessing, training, and inference via standard command-line flags.

---

## 📦 Requirements & Installation

```powershell
pip install -r requirements.txt
```
*(Requires PyTorch with CUDA support and `nnunetv2`)*
