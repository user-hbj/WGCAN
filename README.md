
# Dual-Task Joint RAW/RGB Restoration Network (WGCAN)

This repository provides the official implementation for training and evaluating the network on **SID / MCR** and **LRD** datasets. The framework processes RAW sensor data and simultaneously outputs restored RAW images and enhanced RGB images.

---

## 1. Environment Configuration

The project requires **two independent virtual environments** due to different dependency stacks between the datasets. Please strictly match the versions below:

### 🔹 Environment A: SID / MCR Dataset
* **Python Version:** `3.6.3`
* **PyTorch Version:** `torch==1.10.1`


### 🔹 Environment B: LRD Dataset

* **Python Version:** `3.10`
* **PyTorch Version:** `torch==2.9.0`


---

## 2. Pre-trained Models

The `checkpoint/` directory provides pre-trained weights optimized for the **LRD dataset**. These weights can be used directly for testing, full-image inference, or down-stream fine-tuning.

* **Default Best RAW Model:** `checkpoint/best_raw_model.pth`

---

## 3. Core Files & Pipeline Usage

### 🚀 Step 1: Dataset Preprocessing (`preprocess_dataset.py`)

This script packs the LRD Bayer pattern into a 4-channel RGGB matrix, subtracts black level, normalizes by white point, and pre-multiplies the exposure ratio. It exports full images into `.npy` format to eliminate on-the-fly computational bottlenecks.

```bash
python preprocess_dataset.py

```

> **Output Directory Structure:**
> ```text
> └── processed_dir/
>     ├── input_raw/  --> [0.npy, 1.npy, ...] (Ratio-scaled 4-channel inputs)
>     ├── gt_raw/     --> [0.npy, 1.npy, ...] (Ground-truth RAW)
>     └── gt_rgb/     --> [0.npy, 1.npy, ...] (Ground-truth RGB processed via ISP)
> 
> ```
> 
> 

### 🏋️ Step 2: Training & Validation (`train_WGCAN_LRD_two_L1.py`)

The main training script is configured for the **LRD dataset by default**. It optimizes a combined loss ($0.7 \times \text{L1}_{\text{raw}} + 0.2 \times \text{L1}_{\text{rgb}} + 0.1 \times \text{Wavelet Loss}$), executes validation every 10 epochs, and automatically handles dynamic padding for full-resolution evaluation.

```bash
python train_WGCAN_LRD_two_L1.py \
  --data_dir /path/to/LRD \
  --processed_dir /path/to/processed_train \
  --val_processed_dir /path/to/processed_test \
  --resume True

```

* **Training on SID / MCR:** Replace the `SIDLRDDataset` data loader class inside this script with the corresponding SID/MCR loading module.
* **Checkpoint Multi-Metrics:** Weights are categorized and saved under `alpha_0.5_beta_0.5/` based on their performance:
* `best_raw_psnr_model/` & `best_raw_ssim_model/`
* `best_psnr_model/` & `best_ssim_model/` (for RGB)
* `last_model/` (Snapshot for resuming)



### 📊 Step 3: Evaluation & Testing (`test_LRD.py`)

This script runs full-image inference, handles coordinate reflection padding, crops outputs back to original dimensions, and evaluates peak signal-to-noise ratio (PSNR) and structural similarity (SSIM) across distinct exposure metrics (`-1EV`, `-2EV`, `-3EV`, and `Overall`).

```bash
python test_LRD.py \
  --data_dir /path/to/LRD \
  --processed_dir /path/to/processed_test \
  --test_list LRD_test_list.txt \
  --weights_path ./checkpoint/best_raw_model.pth

```

* **Outputs:** Restored RGB images (`.bmp`) and ground-truths are saved to `Test_Results/denoised` and `Test_Results/clean`. Detailed metric stats are logged in `test_results.log`.

---

## 4. Memory Optimization Instructions

To achieve maximum GPU execution speed, the validation dataloader (`SIDLRDValDataset`) enables **Full RAM Caching** by default, loading all `.npy` structures into system memory during initialization.

**If your workstation runs out of memory (OOM):**

1. Open `train_WGCAN_LRD_two_L1.py`.
2. Locate the `SIDLRDValDataset` implementation.
3. Modify the memory storage list initialization to load files on-demand inside the `__getitem__` method instead of caching them in `__init__` (mirroring the logic used in `test_LRD.py`).

