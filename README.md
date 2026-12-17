# quantum-dermoscopy-ablation

Code for a controlled study of variational and kernel quantum classifiers on dermoscopic lesion classification.
Every model reads the same frozen EfficientNet-B3 features of MILK10k images and is tested on the MILK10k
test split and on HAM10000. Only the small core between the input network and the read-out changes:

| Core | Description |
|---|---|
| Entangled circuit | RY(πq) encoding, n_l layers of RZ·RY·RX, CNOT ring, cross CNOTs, long-range CZ, Hadamard, Pauli-Z read-out |
| Unentangled circuit | the same circuit with every CNOT and CZ removed |
| Classical twin | two-layer tanh perceptron with the same number of trainable parameters |
| Linear head | one linear layer on the features, no core |

The repository also contains the kernel study (fidelity and projected quantum kernels, few-shot rare classes,
geometric difference) and the experiment showing that the unentangled circuit is exactly a sine unit
a·sin(πq) + b·cos(πq).

## Install

```bash
git clone https://github.com/aravindacv/quantum-dermoscopy-ablation.git
cd quantum-dermoscopy-ablation
pip install -r requirements.txt
export PYTHONPATH=$PWD          # Windows PowerShell: $env:PYTHONPATH = (Get-Location)
python -m pytest -q tests       # 9 tests, a few seconds
```

## Data

Download the data archive from Zenodo, https://doi.org/10.5281/zenodo.24826806, and unpack it so that
`data/effb3_features.npz` exists. It holds the
extracted features, the per-run predictions of the sweep and `sweep.csv`; see `data/README.md`.
The images themselves are not redistributed. MILK10k is available from the ISIC Archive
(https://doi.org/10.34970/648456, CC BY-NC 4.0) and HAM10000 from the Harvard Dataverse
(https://doi.org/10.7910/DVN/DBW86T).

## Reproduce

| Step | Script | Hardware | Time | Output |
|---|---|---|---|---|
| 1 | `scripts/01_extract_features.py` | GPU, images | about 10 min | `effb3_features.npz`, `ham_features.npz` (already in the archive) |
| 2 | `scripts/02_sweep.py` | GPU | about 1.5 h | `sweep.csv` and per-run predictions (already in the archive) |
| 3 | `scripts/03_paired_stats.py` | CPU | about 7 min | `results/paired_stats.csv` |
| 4 | `scripts/04_kernels.py` | CPU | about 5 min | `results/kernels/` |
| 5 | `scripts/05_sine.py` | CPU | about 6 min | `results/sine/` |
| 6 | `scripts/06_figures.py` | CPU | under 1 min | `figures/Fig2` to `Fig7` |
| 7 | `scripts/07_real_cases.py` | CPU, images | about 1 min | `figures/Fig8` |
| 8 | `scripts/08_real_image_figures.py` | GPU, images, checkpoint | about 6 min | overview, gallery, occlusion maps, entanglement cases, kernel neighbours |

Steps 3 to 6 need only the archive:

```bash
python scripts/03_paired_stats.py --data data --out results
python scripts/04_kernels.py      --data data --out results
python scripts/05_sine.py         --data data --out results
python scripts/06_figures.py      --data data --results results --out figures
```

Step 8 needs the MILK10k images, the split files (`rarederm_merged_df.csv`, `rarederm_split_rebuilt.json`) and the
fine-tuned EfficientNet-B3 checkpoint. Before drawing anything it re-extracts 32 test images and stops if their
features do not match the archive. It retrains the four heads shown in the figures (10 qubits, 5 layers, seed 42)
and prints their test AUROC next to the archived value; every number shown is saved to `real_image_numbers.json`.

```bash
python scripts/08_real_image_figures.py --data data --milk-images MILK10k_Training_Input \
    --milk-csv rarederm_merged_df.csv --split rarederm_split_rebuilt.json \
    --checkpoint best_efficientnet_b3.pt --out figures
```

Steps 3, 4 and 5 use fixed seeds and give identical numbers on every run on a CPU (times above were measured
on two CPU cores). Step 5 defaults to `--device cpu`, because a GPU uses different random-number streams and
gives slightly different values. Step 2 was run on a Kaggle GPU; its predictions are archived, so steps 3 and 6
do not depend on GPU randomness.

## Training recipes

* Sweep (step 2): raw 1,536-d features; input network Linear(1536, 64), GELU, Dropout(0.1), Linear(64, n_q), tanh;
  AdamW (learning rate 1e-3, weight decay 1e-4), cosine schedule, batch 128, 40 epochs, binary cross-entropy with
  positive-class weights (negatives / positives, capped at 10), best validation epoch.
* Sine experiment (step 5): standardised features; input Linear(1536, n_q), tanh; AdamW (learning rate 3e-3,
  weight decay 1e-4), no schedule, batch 256, 40 epochs, unweighted binary cross-entropy, best validation epoch.
* Kernels (step 4): standardised features, 8 principal components fitted on the training split, one-vs-rest SVM
  (C = 1, balanced class weights), bandwidth chosen on the validation split.

## Layout

```
qda/            simulator, models, metrics, geometric difference
scripts/        steps 1 to 7
tests/          unit tests (gates against dense matrices, normalisation, sine identity, parameter matching)
data/README.md  contents of the Zenodo archive
```

## Citation

See `CITATION.cff`.

## Licence

Code: MIT (see `LICENSE`). Derived data in the Zenodo archive follow the CC BY-NC 4.0 licence of MILK10k.
