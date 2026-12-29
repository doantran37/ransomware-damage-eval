# Damage-based evaluation of hypervisor-level ransomware detection

Analysis code for the manuscript *Calibration, Not Architecture: Damage-Based
Evaluation of Hypervisor-Level Ransomware Detection* (Applied Sciences,
applsci-4773802).

> ⚠️ **This repository contains code only — no experimental data.**
>
> The raw traces are public and are **not** redistributed here: download them
> from the RanSMAP repository linked below. The intermediate artefacts of our
> runs (`*.npz` feature files, per-seed score files, split lists, thresholds)
> were lost when access to the original compute environment ended, and are not
> in our possession. The feature extractor `extract_ext3.py` was lost with them.
>
> Re-running this pipeline therefore requires reimplementing feature extraction
> from Table 2 of the manuscript. A reimplementation will not reproduce the
> published numbers byte-for-byte, so results from it should be reported as a
> fresh, self-consistent set rather than compared against the published tables.

All experiments run on **RanSMAP**, a public dataset of hypervisor-level
storage and memory access traces: https://github.com/manabu-hirano/RanSMAP

## Pipeline

```
RanSMAP traces
   |
   |  extract_ext3.py          <-- NOT INCLUDED (see "Missing" below)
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

## Contents

| folder | contents |
|---|---|
| `pipeline/` | `exp_all.py` — one runner for every detector and protocol; writes per-window scores so the response sweep never retrains. `snap_sim2.py` / `snap_sim3.py` — block-level snapshot simulator computing permanent loss under each policy. |
| `analysis/` | Turns stored scores into the paper's tables: per-model summaries, paired tests, per-family detection, cluster-bootstrap confidence intervals (`analyze_all.py`); family-level testing (`fam_test.py`); exhaustive threshold sweep (`sweep_tau.py`); damage decomposition across hardware (`latency2.py`); inference cost (`bench_infer.py`). |
| `integrity/` | `check_all.py` verifies that a rebuilt feature file indexes the same 530 executions, in the same order, that the stored scores assume. `rebuild_npz.py` reassembles the 530-row frame. |
| `patches/` | Protocol and metric variants applied to the extractor: byte-weighted damage (`patch_bytes.py`), family-only protocol, excluded runs, 24-feature set. |
| `legacy/` | Earlier verified runners the current pipeline was built from. |
| `labels/` | Family labelling and lookup helpers; `family_labels.json`. |

## Protocols

`rand`, `fam`, `famonly`, `famvar`, `hw`, `hwonly`, `mix` — see Section 3.3 of
the manuscript. Single-partition protocols (`rand`, `hwonly`, `mix`) take their
threshold from the family-disjoint scores of the same model and seed.

## Threshold selection

An execution alarms when its running-maximum score satisfies `s >= tau`, ties
counted as alarms. For a calibration set of `n` benign executions and budget
`b`, `tau` is the smallest observed benign score whose exceedance fraction does
not exceed `b`. The smallest attainable non-zero false-alarm rate is `1/n`;
budgets below `1/n` are infeasible on that calibration set.

Two procedures are compared throughout: out-of-fold (what the literature
reports) and strict (calibration executions disjoint from both training and
test partitions).

## Missing from this release

- **`extract_ext3.py`** — the feature extractor that turns raw RanSMAP traces
  into the 24-column window representation. Feature definitions are given in
  Section 3.2 of the manuscript.
- **Generated artefacts** — `ransmap_all.npz`, `ransmap_ext3.npz` and the
  per-seed score files under `results/` are not included. They are regenerated
  by running the pipeline above against RanSMAP.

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
