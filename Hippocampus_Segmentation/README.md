# 🧠 nnU-Net v2 3D Hippocampus Segmentation

An automated, self-configuring deep learning segmentation pipeline utilizing **nnU-Net v2** on **Medical Segmentation Decathlon Task04 (Hippocampus)**.

---

## 📁 Implementation Structure

```
Hippocampus_Segmentation/
├── pipeline_showcase/         # ⭐ Curated 4-stage presentation walkthrough
│   ├── 1_input_data/          # Raw 3D T1 MRI scan & radiologist ground truth labels
│   │   ├── dataset.json
│   │   ├── sample_mri_hippocampus_017.nii.gz
│   │   └── ground_truth_hippocampus_017.nii.gz
│   ├── 2_preprocessing_and_planning/ # Extracted fingerprint & auto-generated architecture plans
│   │   ├── dataset_fingerprint.json
│   │   ├── nnUNetPlans.json
│   │   └── splits_final.json
│   ├── 3_model_and_training/  # Trained 3D U-Net checkpoint, loss curves & network specs
│   │   ├── checkpoint_best.pth  (Trained 3D weights at peak performance)
│   │   ├── progress.png         (Loss curves & validation pseudo-dice plot)
│   │   ├── network_architecture.txt
│   │   └── training_log.txt
│   ├── 4_output_and_evaluation/ # Predicted segmentations & 4-panel visual evidence
│   │   ├── predicted_segmentation_hippocampus_017.nii.gz
│   │   └── quick_demo_showcase.png
│   └── README.md              # Stage-by-stage presentation guide
│
├── docs/                      # 📑 Documentation & Viva Defense
│   ├── VIVA_PREPARATION_GUIDE.md # Comprehensive 22-question viva defense guide
│   └── 1809.10486v1 (1).pdf   # Official nnU-Net Nature Methods research paper
│
├── notebooks/                 # 📓 Jupyter Notebooks
│   ├── nnUNet_pipeline.ipynb  # Interactive local step-by-step pipeline
│   └── nnUNet_v2_Colab_Implementation.ipynb # Executed Colab demonstration
│
├── scripts/                   # ⚙️ Pipeline Scripts
│   ├── download_and_setup_hippocampus.py # MSD archive downloader & converter
│   ├── prepare_dataset.py     # Custom dataset validator & metadata generator
│   └── run_pipeline.py        # CLI workflow runner (plan, train, predict)
│
├── quick_demo.py              # 🚀 15-second one-command live showcase
├── quick_demo_showcase.png    # High-resolution 4-panel visual result
└── requirements.txt           # Pinned dependencies
```

---

## 🚀 Live Demo (15-Second Showcase)

Run the standalone live inference showcase from your terminal:

```powershell
python quick_demo.py
```

### Output Summary:
- **Model Architecture:** 3D Full-Resolution `PlainConvUNet` (4 stages, `Conv3d` + `InstanceNorm3d` + `LeakyReLU`)
- **Execution Device:** CUDA GPU
- **Inference Time:** ~15 seconds
- **Quantitative Performance (Held-out case 017):**
  - **Anterior Hippocampus (Label 1) Dice:** **92.80%**
  - **Posterior Hippocampus (Label 2) Dice:** **91.69%**
  - **Mean Foreground Dice:** **92.25%**
  - **Overall Voxel Accuracy:** **98.78%**

---

## 🎓 Examination & Viva Preparation
For architecture diagrams, loss formulas ($\mathcal{L}_{DC} + \mathcal{L}_{CE}$), hyperparameter details, and 22 categorized viva questions with answers, see [docs/VIVA_PREPARATION_GUIDE.md](docs/VIVA_PREPARATION_GUIDE.md).
