# Phase 6 Data Drift Summary (Evidently)

- **Evidently version**: `0.7.23` (running with `pandas==2.3.3`)
- **Reference dataset**: `train` split features (`n = 44,800`)
- **Comparison (a) — Test split**: `test` split features (`n = 19,200`)
- **Comparison (b) — Simulated shift**: deliberately shifted copy of test features (`n = 19,200`; recency + 3 (capped at 12), history * 1.5, and 15% of ALL rows (sampled from non-Web rows) relabelled to channel = 'Web' (seed 42)) to verify the monitor detects drift.
- **Scope caveat**: This report checks **input covariate drift only**. It does NOT measure whether the model's causal ranking quality (AUUC/uplift) has degraded.

## Overview

| Comparison | Drifted Columns | Total Columns | Share of Drifted Columns |
| --- | ---: | ---: | ---: |
| (a) Reference vs Test (`current_test`) | 0 | 13 | 0.0000 |
| (b) Reference vs Simulated Shift (`current_shifted`) | 4 | 13 | 0.3077 |

## Per-Column Drift Results

| Column | Test Name | Threshold | (a) Test Stat / p-val | (a) Drifted | (b) Shifted Stat / p-val | (b) Drifted |
| --- | --- | ---: | ---: | :---: | ---: | :---: |
| `recency` | Wasserstein distance (normed) | 0.1000 | 0.003863 | No | 0.759679 | YES |
| `history` | Wasserstein distance (normed) | 0.1000 | 0.014461 | No | 0.486476 | YES |
| `mens` | Jensen-Shannon distance | 0.1000 | 0.001386 | No | 0.001386 | No |
| `womens` | Jensen-Shannon distance | 0.1000 | 0.001290 | No | 0.001290 | No |
| `newbie` | Jensen-Shannon distance | 0.1000 | 0.000116 | No | 0.000116 | No |
| `zip_code_Rural` | Jensen-Shannon distance | 0.1000 | 0.000007 | No | 0.000007 | No |
| `zip_code_Surburban` | Jensen-Shannon distance | 0.1000 | 0.001650 | No | 0.001650 | No |
| `zip_code_Urban` | Jensen-Shannon distance | 0.1000 | 0.001680 | No | 0.001680 | No |
| `channel_Multichannel` | Jensen-Shannon distance | 0.1000 | 0.005172 | No | 0.033203 | No |
| `channel_Phone` | Jensen-Shannon distance | 0.1000 | 0.002847 | No | 0.081976 | No |
| `channel_Web` | Jensen-Shannon distance | 0.1000 | 0.006260 | No | 0.100060 | YES |
| `zip_code` | Jensen-Shannon distance | 0.1000 | 0.001786 | No | 0.001786 | No |
| `channel` | Jensen-Shannon distance | 0.1000 | 0.007072 | No | 0.100087 | YES |

## Findings

- **Baseline test split (a)**: `0` of `13` columns drifted (share `0.0000`), consistent with train and test coming from the same stratified RCT split.
- **Simulated shift (b)**: `4` of `13` columns drifted (share `0.3077`): `recency`, `history`, `channel_Web`, `channel`. Columns remaining below threshold (`0.1000`): `mens`, `womens`, `newbie`, `zip_code_Rural`, `zip_code_Surburban`, `zip_code_Urban`, `channel_Multichannel`, `channel_Phone`, `zip_code`.
- **Borderline drift detections (within 5% of threshold)**: `channel_Web` (stat `0.100060` vs threshold `0.1000`), `channel` (stat `0.100087` vs threshold `0.1000`) — detection is borderline, i.e. this shift is near the monitor's detection limit.
- **Causal monitoring caveat**: Detecting input drift does not establish whether CATE or ranking AUUC changed; evaluating causal uplift in production still requires a randomized holdout.
