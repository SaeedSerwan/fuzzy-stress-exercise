# Fuzzy stress-vs-exercise detection on wrist wearables

Code and results for *A Label-Efficient Mamdani Fuzzy Inference System for Separating Mental Stress from Exercise in Wrist Wearables*
(Abdulsattar, Jaber and Al-Balasmeh, manuscript under submission).

## Data

Download from PhysioNet into `data/` next to `code/` (not redistributed here):

| Dataset | DOI |
|---|---|
| Wearable Device Dataset from Induced Stress and Structured Exercise Sessions (main) | 10.13026/he0v-tf17 |
| ScientISST MOVE | 10.13026/hyxq-r919 |
| Wrist PPG During Exercise | 10.13026/C2PQ1X |
| Non-EEG Dataset for Assessment of Neurological Status | 10.13026/C26Q2Z |
| Labeled raw accelerometry: walking, stair climbing and driving | 10.13026/51h0-a262 |

## Environment

Python 3.10, see `requirements.txt`.

## Pipeline (run from `code/`)

| Step | Script(s) | Output |
|---|---|---|
| Windowing and features | `prep.py`, `prep2.py`, `prep3.py` | `results/windows2.csv` |
| Fuzzy system | `fis.py` (15 rules, Mamdani, min/max/centroid) | – |
| Fuzzy LOSO runs and ablations | `fuzzy2.py`, `v2_fuzzy.py`, `v3_nested.py` | `results/v2/pred_Fuzzy_*.csv` |
| Baselines (stress-only detectors and four-class models, same 3 inputs) | `baselines_v4.py` | `results/v2/pred_*.csv` |
| Nested tuning, fuzzy gate, hybrids | `v3_tune.py`, `v3_combine.py`, `v3_gate.py` | `results/v2/tuned_*`, `gate_*`, `hybrid_*` |
| Tables, CIs, Wilcoxon tests, operating curves | `v2_analysis.py table|ci|tests|curves` | `results/v2/main_table.csv` etc. |
| Curve summary with 1000 paired bootstraps (incl. four-class models) | `v5_area.py` | `results/v2/curve_area.csv` |
| Label efficiency | `label_eff.py` | `results/label_eff_all.csv` |
| Wang–Mendel learned-rule baseline | `wang_mendel.py`, `wm_boot.py` | `results/wang_mendel_*.csv` |
| Architecture sensitivity | `sens_arch.py`, `sens_cut_prep.py`, `sens_cut.py`, `sens_out.py`, `sens_pred.py`, `sens_boot.py` | `results/v2/sensitivity_all.csv`, `sens_boot.csv` |
| Random-split reproduction, 15-s windows, cost | `v2_random.py`, `v2_win15b.py`, `v2_cost.py none` | `results/v2/` |
| External validation (frozen models) | `ext_frozen.py`, `ext_scientisst.py`, `ext_sci_summary.py`, `ext_4c.py`, `ext_wrist.py`, `ext_noneeg.py` | `results/ext/` |
| Pre-registered walk/climb/drive test | `ext_walkdrive.py` (locked), `ext_walkdrive_posthoc.py`, `ext_walkdrive_posthoc2.py` (post hoc) | `results/ext/walkdrive_*` |
| Figures | `figures_v2.py`, `figures3.py`, `v3_fig.py`, `fig11_sensitivity.py`, `fig_label_eff.py`, `ext_figure.py`, `graphical_abstract2.py` | `figures/` |

## Repository layout

- `code/` analysis scripts (run from inside `code/`)
- `results/` derived features, per-window predictions and summary tables used in the paper
- `figures/` figures as generated

Scripts named `explore*`, `v4_*` and `v7_*` are exploratory variants that were tested and rejected; they are kept for transparency.

## Pre-registration

`results/ext/PREREGISTRATION_heldout_test.md` was written before the walk/climb/drive data were downloaded.
It records the SHA-256 prefixes of `fis.py` (`9164ec9a3dc2af5f`) and `results/ext/frozen_models.pkl`
(`abbcaf934cee4d14`) and four predictions with fixed decision rules. All four outcomes are reported in the paper.
