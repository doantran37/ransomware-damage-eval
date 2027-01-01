# Supplementary Material (v10)

All values of the main text come from the public RanSMAP traces (https://github.com/manabu-hirano/RanSMAP) and the
released pipeline (https://github.com/doantran37/ransomware-damage-eval). No sample was executed. The score files and the
feature extractor of the original experiment have been lost; the extractor was re-implemented (`code/extract.py`).

## Archives
This directory is the content of `ApplSci_supplementary_v10.zip`, the supplement of the manuscript, without its Word file. The
directory `rerun/` (features, damage curves and the scores of every model and seed) is stored in four parts in `../scores/`. Unpack
all four from the top of the repository, so that `rerun/` lies beside `code/` (see the main README).

## Recomputing the tables
1. Tables from the result files (seconds): `python code/make_tables.py` writes Tables 4 to 19 to `tables/` from `summary/`;
   `python code/text_values.py` writes `tables/Text_values.csv`, the values quoted only in the text (Sections 3.5, 4.6 and 4.8).
2. Result files from the stored scores (no raw trace, no training): `sh code/evaluate.sh`. It recalibrates every threshold,
   recomputes every value and interval, and writes the tables again. Only the retained storage (`disk7.npz`, `per4.json`, `dr7.json`)
   is read as stored, because it needs the raw write traces (step 3).
3. From the raw traces: download RanSMAP; `extract.py` (one execution at a time), `build.py`, then `nest.py` and `fact.py` for training,
   `per4.py` and `dr7.py` for the replayed storage, then step 2.

Python 3.13; package versions in `code/requirements.txt`. The directory `rerun/` can be moved with the variable `RERUN`.

## Files
- `ApplSci_Supplementary_Tables.docx` (Tables S1 to S28) accompanies the article and is not in this repository.
- `executions.csv`: the 530 executions; `index` is the number used everywhere else; `used` = 0 marks the excluded LockBit run.
- `splits.csv`: training and test executions per protocol and fold (`celfam` is `cel` in the paper; `famonly` is the withdrawn protocol).
- `calibration_sets.csv`: calibration and test executions per protocol and fold for the thresholds of the main text.
- `thresholds_all.csv`: every threshold; `failed` = 1 marks a candidate-grid calibration failure, where the fallback threshold just
  above the largest benign calibration score was used. `calibration` is `strict` (nested cross-fitting) or `oof`.
- `results_b05.csv`: per-execution peak score, crossing window (0.5 s each, empty if never crossed) and E at a 5 % budget.
- `termination_per_seed.csv`: benign executions with an alarm per seed, program and budget, famvar thresholds.
- `summary/`: aggregated values and intervals. `tables/`: Tables 4 to 19 as CSV.
- `rerun/nest/{variant}{model}_{part}_{seed}.npz`: running-maximum scores, 530 executions x windows. `o{k}`: model trained without
  pair k; `i{a}_{b}`: without pairs a and b; `full`, `mix`, `rand*`; `C*`: trained on Celeron; `tr_*`: training executions.
  Rows that no reported number reads are set to 0. `nox1_`, `nox2_`, `nox12_`, `noent_`, `no21_`, `W*_`: feature removal, window length.
- `rerun/fact/`: scores of the matched design of Table 11. `rerun/scores/`: scores under the original procedure (Table S7).
- `rerun/all_*.npz`: features (0.5 s only) and E curves; `rerun/curves.npz`: E and L curves in other units; `rerun/disk7.npz`, `per4.json`:
  retained pre-images and periodic snapshots, computed from the write traces.

In `res4.json`, `med` is the median over executions, averaged over seeds. The medians printed in Tables 6, 12 and 13 are
medians of the six values in `fam` (family means). In `pol4.json`, 1 - `kill` is the share of attacks not terminated.

## Code (`code/`)
| Table or figure | Script |
|---|---|
| Tables 4-6, 8, 12-16, S3, S4, S6; Figures 1, 2 | `st.py`, `res4b.py`, `res4c.py`, `res4d.py` |
| Tables 7, 9, 10 | `ext4.py` |
| Table 11 | `fact.py`, `a_fact.py` |
| Tables 17-19, S8; Figure 3 | `pol.py`, `res4b.py` |
| Table 18, equal family weights; check of the alarm counts in Table 7 | `chk6.py` |
| Logit transformation of the scores (Section 3.5) | `chk8.py` |
| Values quoted only in the text | `text_values.py` |
| Fallback thresholds, candidate grid, attacks not terminated, size of E against L | `chk7.py` |
| Storage during attacks; periodic snapshots | `dr7.py`, `per4.py` |
| Table S5 (threshold exchange); Table S7 | `swap4.py`; `a_tau.py` |
| All tables as CSV; figures | `make_tables.py`; `fig4.py` |

`h.py` holds the protocols and the threshold rule and imports the released runner, a copy of which is in `code/released/`.

Intervals: all 6^6 resamples of the six families (E, L) or six benign programs (rates, storage). For L under famvar the means
are over the 130 executions (80 of them Conti) and the resampled families keep their execution counts; Table 18 also gives
equal family weights. Ten seeds, except the logistic regression and the rule, which are deterministic.

## Settings chosen because the manuscript does not state them
Low-entropy threshold 0.3; time origin at the earliest storage write, memory write or storage read; features 10-15 from the
memory-write stream only. Sequence models: width 32, two layers, learning rate 1e-3. The Transformer was not re-run.
