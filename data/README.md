# Data archive (Zenodo, https://doi.org/10.5281/zenodo.24826806)

Unpack the archive here so that `data/effb3_features.npz` exists.

| File | Contents |
|---|---|
| `effb3_features.npz` | for `train_idx`, `val_idx`, `test_idx` (7,336 / 1,572 / 1,572 MILK10k images): `_F` 1,536-d EfficientNet-B3 features, `_P` the fine-tuned network's own sigmoid outputs, `_Y` 11 one-hot labels, `_tone` skin-tone class |
| `ham_features.npz` | `F` features of 7,470 HAM10000 lesions (one image per lesion), `y` class index in the 11-class MILK10k order |
| `sweep.csv` | one row per training run: kind, n_q, n_l, MONET flag, seed, core parameters, validation and test macro AUROC, fairness gap, F1 at 0.5, HAM10000 macro AUROC, seconds |
| `pred_<kind>_<nq>_<nl>_<monet>_<seed>.npy` | sigmoid outputs on the MILK10k test split (1,572 x 11) |
| `ham_<kind>_<nq>_<nl>_<seed>.npy` | sigmoid outputs on HAM10000 (7,470 x 11) |

Class order: AKIEC, BCC, BEN_OTH, BKL, DF, INF, MAL_OTH, MEL, NV, SCCKA, VASC.
`<kind>` is `quantum` (entangled circuit), `noent` (unentangled circuit), `classical` (parameter-matched twin)
or `linear`. Seeds: 42, 7, 123.

The folder `results/` holds the outputs of steps 3 to 5 (`paired_stats.csv`, `kernels/fewshot.csv`, `kernels/geometric_difference.csv`, `sine/sine.csv`), produced on a CPU with the scripts in the code repository.
