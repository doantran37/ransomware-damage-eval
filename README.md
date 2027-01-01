# Damage-based evaluation of hypervisor-level ransomware detection

Code and results for the manuscript *Effects of Threshold Calibration on Damage-Based Evaluation of Hypervisor-Level Ransomware
Detection* (Applied Sciences, applsci-4773802). An earlier version was titled *Calibration, Not Architecture: Damage-Based
Evaluation of Hypervisor-Level Ransomware Detection*.

All experiments use **RanSMAP**, a public dataset of hypervisor-level storage and memory access traces:
https://github.com/manabu-hirano/RanSMAP. The raw traces are not redistributed here.

## Status of the data

- **Original experiment.** The feature extractor (`extract_ext3.py`), the feature files, the per-seed score files, the split lists and
  the thresholds of the original experiment were lost when access to the original compute environment ended. They are not in this
  repository and cannot be restored.
- **Re-run.** The extractor was re-implemented from Table 2 of the manuscript and applied to the public traces, and the models were
  trained and scored again. **The detection, calibration and response-policy results in the main text of the manuscript come from
  this re-run.** Its extractor, code, split lists, thresholds and scores are all in this repository.
- The re-run does not reproduce the original numbers exactly, and for some models (CNN, LSTM) the performance changed substantially.
  Section 5.5 of the manuscript gives the comparison. The original measurements are used in the main text only for the
  computational cost (Section 4.9) and for that comparison.

## Where things are

| Material | Place |
|---|---|
| Re-implemented feature extractor | `ApplSci_supplementary/code/extract.py`, `build.py` |
| Training, calibration and evaluation code, library versions | `ApplSci_supplementary/code/` |
| Released runner and snapshot simulator used by the re-run | `pipeline/exp_all_patched.py`, `pipeline/snap_sim3.py` (identical copies in `ApplSci_supplementary/code/released/`) |
| Executions, split lists, calibration sets | `ApplSci_supplementary/executions.csv`, `splits.csv`, `calibration_sets.csv` |
| Thresholds, with the folds that needed a fallback | `ApplSci_supplementary/thresholds_all.csv` |
| Per-execution results, termination records per seed | `ApplSci_supplementary/results_b05.csv`, `termination_per_seed.csv` |
| Scores of every model and seed, features, damage curves | `scores/ApplSci_scores_v8_1of4.zip` to `_4of4.zip` |
| Tables 4 to 19 and the values quoted only in the text | `ApplSci_supplementary/tables/` |
| Scripts of the original experiment | `pipeline/`, `analysis/`, `integrity/`, `patches/`, `legacy/`, `labels/` |

`ApplSci_supplementary/README.md` describes every file and lists the script behind each table.

## Recomputing the tables from the stored scores

No raw trace and no training is needed. From the top of the repository:

```sh
for f in scores/*.zip; do unzip -q -o "$f"; done      # creates ApplSci_supplementary/rerun/
pip install -r ApplSci_supplementary/code/requirements.txt
sh ApplSci_supplementary/code/evaluate.sh             # a few minutes; rewrites ApplSci_supplementary/tables/
```

The retained-storage values are read as stored because they need the raw write traces. To repeat the experiment from the raw traces
(extraction, training, scoring), follow step 3 in `ApplSci_supplementary/README.md`. `SHA256SUMS` lists the checksums of the
re-run files (`sha256sum -c SHA256SUMS`, before `evaluate.sh` is run).

## Threshold selection in the re-run

An execution alarms when its running-maximum score reaches the threshold. The threshold is the smallest observed benign calibration
score whose exceedance fraction does not exceed the budget. If no such score exists, the fallback threshold just above the largest
benign calibration score is used, and the fold is kept. The main evaluation uses strict calibration (nested cross-fitting);
out-of-fold calibration is a comparison. Sections 3.3 and 3.5 of the manuscript define the protocols and both procedures.

## Scripts of the original experiment

These folders are unchanged. Without the lost extractor and artefacts they do not run from start to finish by themselves. They
calibrate out of fold, and the single-partition protocols (`rand`, `hwonly`, `mix`) take their threshold from the family-disjoint
scores of the same model and seed. The re-run calibrates these protocols separately.

```
RanSMAP traces
   |
   |  extract_ext3.py          <-- lost; re-implemented as ApplSci_supplementary/code/extract.py
   v
ransmap_all.npz                 530 executions: rid, app, coh, y, L, D, X
   |
   |  pipeline/exp_all.py       8 scoring functions x 7 protocols x 10 seeds
   v
results/<batch>/{model}_{protocol}_seed{s}.npz      per-window scores: RM, fold, rid
   |
   +--> analysis/analyze_all.py    tables, paired tests, cluster-bootstrap CIs
   +--> analysis/fam_test.py       family-level inference (6 families, not 60 runs)
   +--> analysis/sweep_tau.py      exhaustive single-threshold Pareto frontier
   +--> pipeline/snap_sim2|3.py    block-level snapshot simulation, permanent loss
```

| folder | contents |
|---|---|
| `pipeline/` | `exp_all.py` — one runner for every detector and protocol; writes per-window scores so the response sweep never retrains. `snap_sim2.py` / `snap_sim3.py` — block-level snapshot simulator computing permanent loss under each policy. |
| `analysis/` | Turns stored scores into the paper's tables: per-model summaries, paired tests, per-family detection, cluster-bootstrap confidence intervals (`analyze_all.py`); family-level testing (`fam_test.py`); exhaustive threshold sweep (`sweep_tau.py`); damage decomposition across hardware (`latency2.py`); inference cost (`bench_infer.py`). |
| `integrity/` | `check_all.py` verifies that a rebuilt feature file indexes the same 530 executions, in the same order, that the stored scores assume. `rebuild_npz.py` reassembles the 530-row frame. |
| `patches/` | Protocol and metric variants applied to the extractor: byte-weighted damage (`patch_bytes.py`), family-only protocol, excluded runs, 24-feature set. |
| `legacy/` | Earlier verified runners the current pipeline was built from. |
| `labels/` | Family labelling and lookup helpers; `family_labels.json`. |

## API keys

`labels/lookup_virustotal.py` and `labels/lookup_families.py` read their
credentials from the environment (`VT_API_KEY`, `ABUSECH_AUTH_KEY`). No keys
are stored in this repository.

## Note on comments

Several scripts carry working comments in Vietnamese.

## Labels file

`labels/family_labels.json` maps malware SHA-256 hashes to family labels. The
labels were obtained by querying abuse.ch MalwareBazaar and VirusTotal with the
scripts in `labels/`. Hashes are public identifiers; the file is included so the
labelling step can be checked. If redistribution of lookup-derived labels is a
concern for your use, delete the file — nothing in `pipeline/` or `analysis/`
reads it.
