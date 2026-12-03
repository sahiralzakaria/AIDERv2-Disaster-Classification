<div align="center">

# AIDERv2 Disaster Classification with a Small CNN Trained from Scratch

**Does augmentation that imitates drone image degradations make a small CNN more robust, and what does it cost on clean images?**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-AIDERv2%20(CC%20BY%204.0)-2ea44f)
![Runs](https://img.shields.io/badge/Experiments-4%20configs%20%C3%97%203%20seeds-blue)

SAHIR ALZAKARIA (259120724) · Instructor: Dr. Öğr. Üyesi ALİ AKDAĞ
Tokat Gaziosmanpaşa University, Computer Engineering (M.Sc.) · *Advanced Computer Vision and Deep Learning* (İleri Bilgisayarlı Görme ve Derin Öğrenme)

[Results](#results) · [Run it](#how-to-run) · [Notebook](AIDERv2_full_pipeline.ipynb) · [Reports](#reports) · [Limitations](#limitations)

</div>

---

## At a glance

| | |
|---|---|
| **Task** | 4-class aerial image classification: Earthquake, Fire, Flood, Normal |
| **Data** | AIDERv2, 16,723 RGB images, 224×224 |
| **Model** | AidNet, a residual CNN trained from scratch (1.95 M parameters, no pretrained weights) |
| **Idea tested** | Training-time augmentation with motion blur, Gaussian noise, low light and JPEG compression |
| **Evaluation** | Official test set (1,654 images), clean and 18 synthetic corrupted copies; 3 seeds per model |
| **Main finding** | Macro-F1 under the corruptions used in training rose from **70.1 % to 91.6 %**; clean macro-F1 fell from **95.5 % to 93.5 %** |

> At the strongest corruption level (severity 3, mean of the six types) the baseline drops to **54.4 %** macro-F1, the augmented model keeps **84.3 %**.
> All numbers on this page are our own experiments unless a published paper is cited.

## Pipeline

```mermaid
flowchart LR
    A[Zenodo AIDERv2<br/>download + MD5 check] --> B[EDA<br/>counts, sizes, duplicates]
    B --> C[Clean split<br/>remove train/val copies<br/>of test images]
    C --> D[Training<br/>AidNet, 3 seeds<br/>model selection on val]
    D --> E[Test<br/>clean + 6 corruptions × 3 severities]
    E --> F[Summary<br/>mean ± std, figures]
```

## Dataset

AIDERv2 (*Aerial Image Dataset for Emergency Response Applications*, version 2) by C. Kyrkou,
[Zenodo 10.5281/zenodo.10891054](https://doi.org/10.5281/zenodo.10891054), licence CC BY 4.0.
It is not stored in this repository; `scripts/download_data.py` (or the notebook) downloads and checks it.

<p align="center"><img src="docs/figures/samples_grid.png" width="620" alt="Three training images per class"></p>

| Split | Earthquake | Fire | Flood | Normal | Total |
|---|---|---|---|---|---|
| Official train | 1,927 | 3,509 | 4,063 | 3,900 | 13,399 |
| Official val | 239 | 439 | 505 | 487 | 1,670 |
| Official test | 239 | 436 | 502 | 477 | 1,654 |
| **Clean train** (used) | 1,896 | 1,431 | 3,919 | 2,952 | 10,198 |
| **Clean val** (used) | 235 | 216 | 495 | 402 | 1,348 |

### Duplicate images across splits

The first scan found near-duplicate candidates of **22.1 %** of the test images in train or val (56.2 % for Fire).
To keep the test set independent, the **official test set is left unchanged** and we remove:
2,502 train images that match a test image, 322 val images that match a test image and 699 train images
that match a val image. A pair counts as a duplicate when the files are identical (MD5), or the 32×32 thumbnails
have correlation r ≥ 0.85 and mean absolute error ≤ 21, or dHash distance ≤ 4 and r ≥ 0.75.

<details>
<summary>Examples of removed pairs and borderline pairs that were kept</summary>

Removed (left: removed image, right: its match)

<img src="outputs/eda/duplicate_review.png" width="800">

Kept (borderline)

<img src="outputs/eda/borderline_review.png" width="800">
</details>

The rule is a pixel heuristic: 42 of the removed matches have different labels and are probably false matches,
and some frames of the same video may remain. A `baseline_official` run trained on the official split shows
how much the choice matters.

## Model: AidNet

| Block | Layers | Output |
|---|---|---|
| Stem | 3×3 conv, stride 2, BN, SiLU | 32 × 112 × 112 |
| Stage 1–4 | residual block: 3×3 conv (stride 2) → BN → SiLU → 3×3 conv → BN; shortcut: 2×2 avg-pool → 1×1 conv → BN | 64×56², 128×28², 192×14², 256×7² |
| Head | global average pooling, dropout 0.3, linear | 4 classes |

1,951,396 parameters. The ECA variant adds efficient channel attention to every residual block (+18 parameters).

## Training setup

| Setting | Value |
|---|---|
| Epochs | up to 50, early stopping after 10 epochs without val macro-F1 gain |
| Batch / optimizer | 64 / AdamW, weight decay 0.05, gradient clipping 5 |
| Learning rate | 1e-3, 3 warm-up epochs, cosine decay |
| Loss | cross-entropy with √(inverse class frequency) weights, label smoothing 0.05 |
| Basic augmentation | random crop (70–100 % area), horizontal flip, mild brightness/contrast |
| Degradation augmentation | with p = 0.5 one of motion blur, Gaussian noise, low light, JPEG (severity 1–3) |
| Hardware | NVIDIA RTX 4050 Laptop GPU, mixed precision; about 10–16 min per run |
| Model selection | best **validation** macro-F1; the test set is used only once, after training |

<p align="center"><img src="docs/figures/corruptions_grid.png" width="820" alt="The six corruptions at severities 1 to 3"></p>
<p align="center"><sub>* Fog and low resolution are never used in training (held-out corruptions).</sub></p>

## Results

### Clean test set (mean ± sample std over seeds 0, 1, 2)

| Model | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted F1 |
|---|---|---|---|---|---|
| Baseline (clean split) | 95.71 ± 0.28 | 95.51 ± 0.33 | 95.58 ± 0.23 | 95.53 ± 0.28 | 95.71 ± 0.28 |
| **+ Degradation augmentation** | 93.71 ± 0.64 | 93.39 ± 0.82 | 93.79 ± 0.54 | 93.53 ± 0.70 | 93.72 ± 0.64 |
| + ECA attention | 95.63 ± 0.82 | 95.22 ± 1.01 | 95.38 ± 0.63 | 95.28 ± 0.84 | 95.63 ± 0.82 |
| Baseline (official split) | 96.67 ± 0.21 | 96.17 ± 0.24 | 96.48 ± 0.25 | 96.32 ± 0.24 | 96.68 ± 0.21 |

<p align="center"><img src="docs/figures/results_overview.png" width="860" alt="Clean and corrupted macro-F1 per model"></p>

### Robustness to corruptions (macro-F1 %)

| Model | Clean test | Corruptions used in training | Held-out corruptions (fog, low-res) |
|---|---|---|---|
| Baseline (clean split) | 95.53 ± 0.28 | 70.10 ± 0.98 | 74.86 ± 0.23 |
| **+ Degradation augmentation** | 93.53 ± 0.70 | 91.57 ± 0.44 | 82.82 ± 0.76 |
| + ECA attention | 95.28 ± 0.84 | 70.61 ± 3.36 | 76.22 ± 1.24 |
| Baseline (official split) | 96.32 ± 0.24 | 73.17 ± 1.79 | 74.66 ± 1.10 |

<p align="center"><img src="docs/figures/robustness_by_severity.png" width="900" alt="Macro-F1 against severity for each corruption"></p>

| Corruption (severity 3) | Baseline | + Degradation aug. | + ECA |
|---|---|---|---|
| Motion blur | 65.1 | **90.6** | 69.8 |
| Gaussian noise | 32.3 | **91.6** | 36.9 |
| Low light | 28.0 | **87.7** | 19.4 |
| JPEG | 85.1 | **89.8** | 85.8 |
| Fog* | 62.5 | 55.8 | **63.4** |
| Low resolution* | 53.7 | **90.2** | 58.2 |

* Augmentation keeps macro-F1 almost flat for the four corruptions it was trained on.
* Of the held-out corruptions, low resolution improves strongly (it resembles blur), while **fog gets worse**.
* ECA attention gives no clear gain on clean or corrupted images.

### Per-class results (baseline, clean test)

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| Earthquake | 93.56 | 95.12 | 94.33 | 239 |
| Fire | 98.01 | 94.34 | 96.14 | 436 |
| Flood | 95.71 | 97.68 | 96.68 | 502 |
| Normal | 94.78 | 95.18 | 94.98 | 477 |

<details>
<summary>Confusion matrix (sum of the three seeds) and figures per run</summary>

| True \ Predicted | Earthquake | Fire | Flood | Normal |
|---|---|---|---|---|
| **Earthquake** | **682** | 3 | 21 | 11 |
| **Fire** | 15 | **1234** | 12 | 47 |
| **Flood** | 13 | 5 | **1471** | 17 |
| **Normal** | 19 | 17 | 33 | **1362** |

The most frequent error is Fire → Normal (thin or distant smoke), then Normal → Flood (roads or wet ground).

| Baseline, seed 0 | + Degradation augmentation, seed 0 |
|---|---|
| <img src="outputs/runs/baseline/seed0/test/confusion_matrix.png" width="380"> | <img src="outputs/runs/degradation/seed0/test/confusion_matrix.png" width="380"> |
| <img src="outputs/runs/baseline/seed0/curves.png" width="420"> | <img src="outputs/runs/degradation/seed0/curves.png" width="420"> |

Every run folder `outputs/runs/<experiment>/seed<n>/` holds its training history, curves, run settings,
classification report, predictions and corrupted-test results.
</details>

<p align="center"><img src="docs/figures/per_class_recall.png" width="760" alt="Recall per class, clean and corrupted"></p>

<details>
<summary>Grad-CAM of the most confident mistakes (baseline, seed 0)</summary>

<img src="outputs/runs/baseline/seed0/test/misclassified_gradcam.png" width="420">
</details>

### Context: published AIDERv2 results

Published values are copied from the papers, not reproduced here. Protocols, model sizes and F1 definitions differ,
so this is context, not a ranking.

| Work | Model (parameters) | Metric | Result |
|---|---|---|---|
| EmergencyNet, value from the TakuNet paper | 90,704 | F1 | 0.952 |
| Shianios et al. 2024, DiRecNetV2 | 799,380 | weighted F1 | 0.964 |
| Rossi et al. 2025, TakuNet | 37,444 | F1 | 0.954 (FP32) / 0.958 (FP16) |
| Nedeljković 2025, GlimmerNet (preprint) | 31,204 | weighted F1 | 0.966 |
| Kyrkou 2026, picoEmergencyNet | ≈ 23 k | F1 / "accuracy" | 0.961 |
| **This work**, AidNet, official split | 1,951,396 | weighted F1 | 0.967 ± 0.002 |
| **This work**, AidNet, clean split | 1,951,396 | weighted F1 | 0.957 ± 0.003 |

## How to run

### 1. Set up (Windows, Python venv, NVIDIA GPU)

```bat
git clone https://github.com/sahiralzakaria/AIDERv2-Disaster-Classification.git
cd AIDERv2-Disaster-Classification
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

On Linux or macOS use `source .venv/bin/activate` and the PyTorch command for your platform from
[pytorch.org](https://pytorch.org/get-started/locally/).

### 2a. Everything in one notebook

Open [`AIDERv2_full_pipeline.ipynb`](AIDERv2_full_pipeline.ipynb) in VS Code or Jupyter, choose the `.venv` kernel and
*Run All*. It downloads the data, shows the EDA, builds the clean split, trains with a live plot, evaluates and
draws the summary. Finished steps are skipped, so with this repository it shows the stored results without
retraining. Set `QUICK = True` in the first cell for a test of a few minutes.

### 2b. Or step by step

```bat
python scripts/download_data.py      :: ~1.5 GB from Zenodo, MD5-checked
python scripts/inspect_data.py       :: EDA and duplicate scan
python scripts/prepare_splits.py     :: official and clean manifests, normalisation stats
python scripts/run_all.py            :: 4 experiments x 3 seeds: train, evaluate, summarize (~3 h on RTX 4050)
python scripts/make_readme_figures.py
```

Single runs: `python scripts/train.py --config configs/degradation.json --seed 0`, then
`python scripts/evaluate.py --run outputs/runs/degradation/seed0`.

Model weights (`*.pt`, about 8 MB each) are not in the repository except the seed-0 checkpoints of the baseline and
the degradation model (`outputs/runs/{baseline,degradation}/seed0/best.pt`).

## Repository layout

```
├── AIDERv2_full_pipeline.ipynb     whole project in one notebook
├── src/aidnet/                 model, data loading, corruptions, metrics, training loop, plots
├── scripts/                    download, inspect, split, train, evaluate, summarize, run_all, README figures
├── configs/                    baseline, degradation, eca, baseline_official
├── data/splits/                official.csv, clean.csv, stats.json (images are downloaded, not stored)
├── outputs/eda/                data report, duplicate lists and review sheets, sample images
├── outputs/runs/               12 runs: history, curves, test reports, predictions, corrupted-test results
├── outputs/results/            summary.csv / .md, per_class_recall.csv, robustness.png
├── docs/figures/               figures used in this README
├── Odev1/                      Assignment 1: literature review (Turkish; DOCX, PDF)
└── Odev2/                      Assignment 2: presentation (Turkish; PPTX, PDF)
```

## Reports

The two course reports are kept in Turkish, the language in which they were submitted.

| Report | PDF | Source |
|---|---|---|
| Assignment 1, literature review | [PDF](Odev1/Odev1_259120724_SAHIR_ALZAKARIA.pdf) | [DOCX](Odev1/Odev1_259120724_SAHIR_ALZAKARIA.docx) |
| Assignment 2, implementation and results | [PDF](Odev2/Odev2_259120724_SAHIR_ALZAKARIA.pdf) | [PPTX](Odev2/Odev2_259120724_SAHIR_ALZAKARIA.pptx) |

## Limitations

* Corruptions are simple simulations; real drone footage can differ.
* The duplicate rule is a heuristic without source or video identifiers.
* One dataset and three seeds per configuration; cuDNN can still cause small run-to-run differences.
* AidNet is far larger than the compact models in the literature; the study targets robustness, not efficiency.

## References

1. C. Kyrkou, AIDERv2 dataset, Zenodo, 2024. https://doi.org/10.5281/zenodo.10891054
2. C. Kyrkou and T. Theocharides, "EmergencyNet," IEEE JSTARS, 2020. https://doi.org/10.1109/jstars.2020.2969809
3. D. Shianios, P. S. Kolios and C. Kyrkou, "DiRecNetV2," SN Computer Science, 2024. https://doi.org/10.1007/s42979-024-03066-y
4. D. Rossi, G. Borghi and R. Vezzani, "TakuNet," WACV Workshops, 2025. https://doi.org/10.1109/wacvw65960.2025.00044
5. Đ. Nedeljković, "GlimmerNet," arXiv preprint, 2025. https://arxiv.org/abs/2512.07391
6. C. Kyrkou, "picoEmergencyNet," IJCNN, 2026. https://doi.org/10.1109/ijcnn69854.2026.11729718
7. Q. Wang et al., "ECA-Net," CVPR, 2020. https://doi.org/10.1109/CVPR42600.2020.01155
8. R. R. Selvaraju et al., "Grad-CAM," ICCV, 2017. https://doi.org/10.1109/ICCV.2017.74
9. I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," ICLR, 2019. https://arxiv.org/abs/1711.05101
