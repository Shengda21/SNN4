# Certifying the Alarms of Compressed Fractional Spiking Detectors within a Memory Budget

Code for the paper of the same title.

A detector built from fractional integrate-and-fire neurons weights its whole past by a power law. To fit device memory, the history of each neuron is compressed into a sum of exponentials. A certificate runs beside the compressed detector (the candidate) and proves, frame by frame, that each alarm equals the alarm of the full-history detector (the reference). The certificate keeps two nonnegative histories, one of state magnitudes and one of past reset errors. These histories can be stored in binary32 and read with a corrected query that keeps every read an upper bound.

The test case is atrial fibrillation alarms on long-term ECG (AFDB, LTAFDB, SHDB-AF and BUT CGM from PhysioNet).

## Requirements

Python 3.12 on Linux. The experiments ran with:

```
pip install -r requirements.txt
```

Numba compiles each kernel on first use and caches it next to the source.

## Layout

```
code/       detector, reference, certificates, experiment runners, checks, analyses, figures
tests/      unit tests
protocol/   experiment plans and kernel banks
data/       raw recordings and extracted features (created by the download scripts)
results/    readout models, references and experiment outputs (created by the runners)
figures/    figure PDFs (created by the fig_*.py scripts)
```

All commands below run from the repository root.

## Names in the code

| Paper | Code |
|---|---|
| reference detector | `ecg_reference.full_history`; saved as `results/comparisons/<model>/<dataset>/<record>/full_reference.npz` |
| candidate, nominal bank | `ecg_model`; banks in `protocol/*banks*.json` |
| refitted bank (K=50) | bank `legacy_positive_refit` (`positive_refitted_fit` in `protocol/signed_defect_bank_v1.json`) |
| quadrature bank | banks `logquad_31`, `logquad_40`, `logquad_50` |
| binary64 fine | arm kind `full_fine` (`*_samebank_full64`), `ecg_reset_envelope.solve(policy='full_fine')` |
| binary64 uniform | arm kind `uniform` (`b48_uniform_g40`, ...), `ecg_reset_envelope.solve(policy='uniform')` |
| corrected fine | arm kind `inflated` (`b48_inflated`), `ecg_inflated_bound` |
| corrected uniform | arm kind `inflated_uniform` (`b48_inflated_uniform_g64`), `ecg_inflated_uniform` |
| upward-rounded fine | arm kind `mixed` (`b48_strict_updating`), `ecg_mixed_bound` |
| sharp reset image | `reset_policy='tight'` in `ecg_reset_envelope` |
| model 321, 322, 323 | `results/task/models/fexternal_frac_a06_s{321,322,323}.npz` |

## Reproducing the results

### 1. Data

```
python code/ecg_data.py dl --dataset afdb --raw-root data/raw
python code/ecg_data.py dl --dataset ltafdb --raw-root data/raw
python code/ecg_shdb_prepare.py download --raw-root data/raw --out-root data/features
python code/ecg_shdb_prepare.py features --raw-root data/raw --out-root data/features
python code/prepare_but_cgm.py download
python code/prepare_but_cgm.py features
```

Recordings are fetched from PhysioNet; see each database page for its license.

| Database | DOI |
|---|---|
| MIT-BIH Atrial Fibrillation Database 1.0.0 | 10.13026/C2MW2D |
| Long-Term AF Database 1.0.0 | 10.13026/C2QG6Q |
| SHDB-AF 1.0.1 | 10.13026/n6yq-fq90 |
| BUT CGM 1.0.0 | 10.13026/hv8f-3w60 |

### 2. Features, readout models and references

```
python code/ecg_pipeline.py
python code/ecg_shdb_reference.py --ecg-root .
```

`ecg_pipeline.py` extracts the AFDB and LTAFDB features, runs record-disjoint cross-validation on AFDB, trains the three readout models on all of AFDB and computes the full-history references on LTAFDB. The three readout models are included as `results/task/models/fexternal_frac_a06_s{321,322,323}.npz`, so the runners need no retraining. `ecg_shdb_reference.py` adds the SHDB-AF references. BUT CGM references are computed by `run_recent_extension.py`, and AFDB references for the ladder by `run_agreement_ladder.py`.

### 3. Kernel banks

The banks used in the paper are in `protocol/`. To rebuild them:

```
python code/build_signed_defect_bank.py
python code/build_reset_balance_budget_banks.py
python code/ecg_logquad_bank.py
python code/merge_extension_banks.py
```

### 4. Experiments

Diagnostics behind the design (prefix and continuing tests, reset image, signed defect, partial fine histories):

```
python code/ecg_revision_mechanism.py --ecg-root . --out results/revision_mechanism
python code/ecg_reset_experiment.py --stage pilot --out results/reset_envelope
python code/ecg_signed_defect_experiment.py --stage mechanism --out results/signed_defect_v1_mechanism
python code/ecg_signed_defect_experiment.py --stage validation --out results/signed_defect_simple_validation
python code/run_sparse_fine.py --plan protocol/sparse_fine_plan.json --out results/sparse_fine_v1
python code/diagnose_sparse_guards.py
```

Ten configurations at 32 and 48 KiB on the 27 diagnostic pairs, then the 519 reserved pairs:

```
python code/run_bound_storage.py --plan protocol/bound_storage_inflated_plan.json --out results/bound_storage_inflated_v1
python code/run_bound_confirmation.py --out results/bound_storage_confirmation_v1 --primary-out results/bound_storage_inflated_v1
```

Seven configurations with the refitted and quadrature banks, on the diagnostic pairs and on BUT CGM:

```
python code/run_recent_extension.py --plan protocol/recent_methods_plan.json --out results/recent_methods_v1 --stage infer
python code/run_recent_extension.py --plan protocol/recent_methods_plan.json --out results/recent_methods_v1 --stage timing
python code/run_recent_extension.py --plan protocol/recent_external_plan.json --out results/recent_external_v1 --stage infer
```

Kernel accuracy ladder (twelve banks, 69 development and 582 evaluation pairs; needs the BUT CGM references):

```
python code/run_agreement_ladder.py
```

Each runner sets one numerical thread per process and resumes from completed cases. Timings are only meaningful on an otherwise idle machine.

### 5. Checks

The checks read saved arrays only and compare every certified alarm and spike with the reference.

```
python code/check_bound_storage.py --out results/bound_storage_inflated_v1 --plan protocol/bound_storage_inflated_plan.json
python code/check_bound_confirmation.py --out results/bound_storage_confirmation_v1 --primary-out results/bound_storage_inflated_v1
python code/check_recent_extension.py --out results/recent_methods_v1
python code/check_recent_extension.py --out results/recent_external_v1
python code/check_sparse_fine.py --out results/sparse_fine_v1
```

### 6. Analyses and figures

```
python code/analyze_agreement_ladder.py
python code/analyze_bound_storage_results.py --no-figure
python code/analyze_recent_extension.py
python code/analyze_certificate_headroom.py
python code/summarize_certificate_headroom.py
python code/analyze_but_alarm_rates.py

python code/fig_diagnostics.py
python code/fig_ladder.py
python code/fig_budget.py
python code/fig_reserved.py
```

| Script | Output | Paper |
|---|---|---|
| `fig_diagnostics.py` | `figures/fig2_diagnostics.pdf` | Fig. 3 |
| `fig_ladder.py` | `figures/fig_ladder.pdf` | Fig. 4 |
| `fig_budget.py` | `figures/fig3_budget.pdf` | Fig. 5 |
| `fig_reserved.py` | `figures/fig4_reserved.pdf` | Fig. 6 |

`fig_reserved.py` reads `results/precision_route_analysis_v1`, written by `analyze_bound_storage_results.py`.

## Tests

```
PYTHONPATH=code python -m unittest discover -s tests
```

One test reads all three readout models in `results/task/models` and is skipped when they are absent.

## License

MIT; see `LICENSE`.
