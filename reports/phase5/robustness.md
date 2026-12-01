# Phase 5a Robustness Analysis

Intent-to-treat evaluation on the static Hillstrom email dataset (64,000 rows).

## Part 1: Split-Seed Stability

Repeated 70/30 arm-stratified splits for seeds `0..9` (`10` seeds). Models use fixed Phase 3 hyperparameters without tuning or within-seed bootstrap. Seed `42` (`reference (Phase 2-4 split)`) is shown in the per-seed table for comparison and excluded from all `0..9` summary statistics.

### Test ATE Across Seeds

| Target | Seeds | Mean | SD | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| conversion | 10 | 0.00475 | 0.00135 | 0.00311 | 0.00694 |
| visit | 10 | 0.06019 | 0.00234 | 0.05688 | 0.06344 |
| spend | 10 | 0.5632 | 0.2166 | 0.2302 | 0.8045 |

### Test AUUC Across Seeds

| Target | Model | Seeds | Mean | SD | Min | Max | AUUC > 0 | AUUC > Response |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| conversion | Response model | 10 | 0.00021 | 0.00018 | -0.00008 | 0.00052 | 8 / 10 | — |
| conversion | S-learner | 10 | 0.00013 | 0.00013 | -0.00007 | 0.00037 | 9 / 10 | 2 / 10 |
| conversion | T-learner | 10 | 0.00007 | 0.00013 | -0.00016 | 0.00023 | 8 / 10 | 3 / 10 |
| conversion | DR-learner | 10 | 0.00023 | 0.00026 | 0.00004 | 0.00084 | 10 / 10 | 4 / 10 |
| visit | Response model | 10 | 0.00160 | 0.00076 | 0.00045 | 0.00249 | 10 / 10 | — |
| visit | S-learner | 10 | 0.00168 | 0.00050 | 0.00087 | 0.00243 | 10 / 10 | 4 / 10 |
| visit | T-learner | 10 | 0.00071 | 0.00065 | -0.00043 | 0.00201 | 9 / 10 | 1 / 10 |
| visit | DR-learner | 10 | 0.00100 | 0.00046 | 0.00044 | 0.00161 | 10 / 10 | 2 / 10 |

<details>
<summary>Per-seed AUUC and ATE values (seeds 0..9, plus seed 42 reference)</summary>

| Seed | Target | ATE | Response AUUC | S-learner AUUC | T-learner AUUC | DR-learner AUUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | conversion | 0.00421 | -0.00008 | 0.00031 | 0.00006 | 0.00017 |
| 0 | visit | 0.05851 | 0.00220 | 0.00162 | -0.00043 | 0.00050 |
| 1 | conversion | 0.00624 | 0.00025 | 0.00020 | 0.00013 | 0.00005 |
| 1 | visit | 0.06344 | 0.00117 | 0.00183 | 0.00115 | 0.00108 |
| 2 | conversion | 0.00335 | 0.00016 | 0.00013 | -0.00016 | 0.00023 |
| 2 | visit | 0.06242 | 0.00171 | 0.00168 | 0.00103 | 0.00147 |
| 3 | conversion | 0.00405 | 0.00052 | 0.00037 | 0.00021 | 0.00027 |
| 3 | visit | 0.05898 | 0.00249 | 0.00243 | 0.00201 | 0.00044 |
| 4 | conversion | 0.00342 | -0.00007 | 0.00005 | 0.00017 | 0.00084 |
| 4 | visit | 0.06313 | 0.00228 | 0.00166 | 0.00043 | 0.00126 |
| 5 | conversion | 0.00569 | 0.00024 | 0.00009 | -0.00013 | 0.00013 |
| 5 | visit | 0.05773 | 0.00086 | 0.00208 | 0.00089 | 0.00147 |
| 6 | conversion | 0.00592 | 0.00014 | -0.00007 | 0.00016 | 0.00004 |
| 6 | visit | 0.05867 | 0.00067 | 0.00133 | 0.00026 | 0.00105 |
| 7 | conversion | 0.00460 | 0.00033 | 0.00005 | 0.00005 | 0.00005 |
| 7 | visit | 0.05688 | 0.00045 | 0.00105 | 0.00042 | 0.00044 |
| 8 | conversion | 0.00311 | 0.00022 | 0.00011 | 0.00004 | 0.00005 |
| 8 | visit | 0.06110 | 0.00173 | 0.00087 | 0.00036 | 0.00068 |
| 9 | conversion | 0.00694 | 0.00036 | 0.00006 | 0.00023 | 0.00049 |
| 9 | visit | 0.06101 | 0.00240 | 0.00226 | 0.00096 | 0.00161 |
| 42 (reference (Phase 2-4 split)) | conversion | 0.00303 | 0.00014 | 0.00001 | 0.00002 | 0.00042 |
| 42 (reference (Phase 2-4 split)) | visit | 0.06430 | 0.00393 | 0.00339 | 0.00236 | 0.00194 |

</details>

![Seed stability AUUC](seed_stability.png)

## Part 2: Each Email Arm Separately (Seed 42 Split)

Fixed Phase 2 split (`seed=42`), keeping only the named email arm and `No E-Mail` (dropping the other email arm). Bootstrap uses `500` arm-stratified resamples of the test subset with `seed=42` and fixed model scores.

| Treated Arm | Target | Model | Train N | Test N | AUUC [95% CI] | Test ATE [95% CI] |
| --- | --- | --- | ---: | ---: | --- | --- |
| Mens E-Mail | conversion | Response model | 29,829 | 12,784 | -0.00003 [-0.00054, 0.00046] | 0.00469 [0.00110, 0.00782] |
| Mens E-Mail | conversion | S-learner | 29,829 | 12,784 | 0.00015 [-0.00032, 0.00075] | 0.00469 [0.00110, 0.00782] |
| Mens E-Mail | visit | Response model | 29,829 | 12,784 | 0.00320 [0.00134, 0.00477] | 0.07635 [0.06421, 0.08894] |
| Mens E-Mail | visit | S-learner | 29,829 | 12,784 | 0.00259 [0.00066, 0.00449] | 0.07635 [0.06421, 0.08894] |
| Womens E-Mail | conversion | Response model | 29,885 | 12,808 | 0.00008 [-0.00041, 0.00052] | 0.00137 [-0.00222, 0.00496] |
| Womens E-Mail | conversion | S-learner | 29,885 | 12,808 | 0.00031 [-0.00019, 0.00091] | 0.00137 [-0.00222, 0.00496] |
| Womens E-Mail | visit | Response model | 29,885 | 12,808 | 0.00409 [0.00254, 0.00556] | 0.05230 [0.04058, 0.06361] |
| Womens E-Mail | visit | S-learner | 29,885 | 12,808 | 0.00318 [0.00145, 0.00496] | 0.05230 [0.04058, 0.06361] |

## Part 3: Decile Uplift Analysis (Seed 42 Split)

Test rows (`n = 19,200`) are ranked descending by predicted score and split into 10 equal-size bins (decile 1 = highest score, decile 10 = lowest score). Confidence intervals are 95% Wald intervals for the difference of two independent proportions.

![Decile uplift plots](decile_uplift.png)

### S-learner — conversion (Test ATE = 0.00303)

All 10 deciles contain both treated and control rows.

| Decile | N | Treated | Control | Treated Rate | Control Rate | Uplift | 95% Wald CI |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1,920 | 1,291 | 629 | 0.01472 | 0.01272 | 0.00200 | [-0.00895, +0.01295] |
| 2 | 1,920 | 1,266 | 654 | 0.01106 | 0.01070 | 0.00036 | [-0.00941, +0.01012] |
| 3 | 1,920 | 1,290 | 630 | 0.01550 | 0.01111 | 0.00439 | [-0.00621, +0.01500] |
| 4 | 1,920 | 1,287 | 633 | 0.01166 | 0.00316 | 0.00850 | [+0.00118, +0.01581] |
| 5 | 1,920 | 1,276 | 644 | 0.00784 | 0.00932 | -0.00148 | [-0.01034, +0.00738] |
| 6 | 1,920 | 1,249 | 671 | 0.00721 | 0.00447 | 0.00273 | [-0.00416, +0.00963] |
| 7 | 1,920 | 1,278 | 642 | 0.01174 | 0.00467 | 0.00706 | [-0.00085, +0.01498] |
| 8 | 1,920 | 1,313 | 607 | 0.00838 | 0.00494 | 0.00344 | [-0.00401, +0.01088] |
| 9 | 1,920 | 1,288 | 632 | 0.00543 | 0.00633 | -0.00089 | [-0.00827, +0.00648] |
| 10 | 1,920 | 1,270 | 650 | 0.01496 | 0.01077 | 0.00419 | [-0.00618, +0.01456] |

### S-learner — visit (Test ATE = 0.06430)

All 10 deciles contain both treated and control rows.

| Decile | N | Treated | Control | Treated Rate | Control Rate | Uplift | 95% Wald CI |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1,920 | 1,271 | 649 | 0.23997 | 0.11402 | 0.12595 | [+0.09205, +0.15985] |
| 2 | 1,920 | 1,287 | 633 | 0.18726 | 0.10269 | 0.08457 | [+0.05274, +0.11641] |
| 3 | 1,920 | 1,295 | 625 | 0.16602 | 0.09120 | 0.07482 | [+0.04449, +0.10516] |
| 4 | 1,920 | 1,290 | 630 | 0.16977 | 0.08413 | 0.08564 | [+0.05582, +0.11547] |
| 5 | 1,920 | 1,293 | 627 | 0.14695 | 0.11643 | 0.03052 | [-0.00115, +0.06218] |
| 6 | 1,920 | 1,282 | 638 | 0.12793 | 0.09561 | 0.03231 | [+0.00307, +0.06155] |
| 7 | 1,920 | 1,251 | 669 | 0.13989 | 0.08670 | 0.05319 | [+0.02448, +0.08190] |
| 8 | 1,920 | 1,308 | 612 | 0.13303 | 0.09967 | 0.03335 | [+0.00332, +0.06339] |
| 9 | 1,920 | 1,257 | 663 | 0.16547 | 0.10860 | 0.05688 | [+0.02552, +0.08823] |
| 10 | 1,920 | 1,274 | 646 | 0.19231 | 0.12539 | 0.06692 | [+0.03345, +0.10039] |

### Response model — conversion (Test ATE = 0.00303)

All 10 deciles contain both treated and control rows.

| Decile | N | Treated | Control | Treated Rate | Control Rate | Uplift | 95% Wald CI |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1,920 | 1,278 | 642 | 0.02113 | 0.00935 | 0.01178 | [+0.00094, +0.02262] |
| 2 | 1,920 | 1,236 | 684 | 0.01052 | 0.01316 | -0.00264 | [-0.01290, +0.00762] |
| 3 | 1,920 | 1,287 | 633 | 0.01554 | 0.00948 | 0.00606 | [-0.00407, +0.01619] |
| 4 | 1,920 | 1,284 | 636 | 0.01246 | 0.00786 | 0.00460 | [-0.00456, +0.01376] |
| 5 | 1,920 | 1,299 | 621 | 0.00770 | 0.00644 | 0.00126 | [-0.00663, +0.00914] |
| 6 | 1,920 | 1,299 | 621 | 0.00616 | 0.00644 | -0.00028 | [-0.00788, +0.00731] |
| 7 | 1,920 | 1,288 | 632 | 0.00776 | 0.00633 | 0.00143 | [-0.00639, +0.00926] |
| 8 | 1,920 | 1,281 | 639 | 0.01015 | 0.01095 | -0.00081 | [-0.01057, +0.00895] |
| 9 | 1,920 | 1,271 | 649 | 0.00551 | 0.00462 | 0.00088 | [-0.00573, +0.00750] |
| 10 | 1,920 | 1,285 | 635 | 0.01167 | 0.00315 | 0.00852 | [+0.00121, +0.01584] |

### Response model — visit (Test ATE = 0.06430)

All 10 deciles contain both treated and control rows.

| Decile | N | Treated | Control | Treated Rate | Control Rate | Uplift | 95% Wald CI |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1,920 | 1,296 | 624 | 0.28472 | 0.17147 | 0.11325 | [+0.07480, +0.15170] |
| 2 | 1,920 | 1,279 | 641 | 0.21423 | 0.14977 | 0.06446 | [+0.02884, +0.10008] |
| 3 | 1,920 | 1,251 | 669 | 0.20863 | 0.12556 | 0.08307 | [+0.04935, +0.11680] |
| 4 | 1,920 | 1,289 | 631 | 0.17921 | 0.08241 | 0.09680 | [+0.06682, +0.12678] |
| 5 | 1,920 | 1,265 | 655 | 0.17549 | 0.10076 | 0.07473 | [+0.04357, +0.10589] |
| 6 | 1,920 | 1,303 | 617 | 0.15503 | 0.11994 | 0.03509 | [+0.00279, +0.06739] |
| 7 | 1,920 | 1,280 | 640 | 0.12578 | 0.09531 | 0.03047 | [+0.00136, +0.05958] |
| 8 | 1,920 | 1,274 | 646 | 0.13030 | 0.07895 | 0.05135 | [+0.02353, +0.07917] |
| 9 | 1,920 | 1,300 | 620 | 0.12154 | 0.05806 | 0.06347 | [+0.03789, +0.08905] |
| 10 | 1,920 | 1,271 | 649 | 0.07238 | 0.04314 | 0.02924 | [+0.00809, +0.05039] |

## Limitations

- **No within-seed model-fitting uncertainty**: Part 1 uses deterministic hyperparameters (`random_state=42`) per split, and Part 2 bootstraps only the test set with model scores fixed.
- **Overlapping splits across seeds**: The split seeds `0..9` resample 70/30 partitions from the same 64,000-row dataset, so the resulting test sets overlap and are not independent experiments.
- **Fixed hyperparameters**: All models use the fixed Phase 3 LightGBM and HistGradientBoosting defaults without per-seed or per-arm tuning.
- **Hillstrom dataset scope only**: Results reflect one 64,000-row 2-week email campaign with intent-to-treat assignment (no email-open flags).

## Findings

- **ATE across 10 splits**: Conversion test ATE averages `0.00475` (SD `0.00135`, range `[0.00311, 0.00694]`). Visit test ATE averages `0.06019` (SD `0.00234`, range `[0.05688, 0.06344]`). Spend test ATE averages `0.5632` (SD `0.2166`, range `[0.2302, 0.8045]`).
- **Where seed 42 falls vs seeds 0..9**: Test ATE: conversion `0.00303` (below range vs `[0.00311, 0.00694]`); visit `0.06430` (above range vs `[0.05688, 0.06344]`); spend `0.4794` (within range vs `[0.2302, 0.8045]`). Test AUUC: conversion: `Response model` `0.00014` (within range vs `[-0.00008, 0.00052]`), `S-learner` `0.00001` (within range vs `[-0.00007, 0.00037]`), `T-learner` `0.00002` (within range vs `[-0.00016, 0.00023]`), `DR-learner` `0.00042` (within range vs `[0.00004, 0.00084]`); visit: `Response model` `0.00393` (above range vs `[0.00045, 0.00249]`), `S-learner` `0.00339` (above range vs `[0.00087, 0.00243]`), `T-learner` `0.00236` (above range vs `[-0.00043, 0.00201]`), `DR-learner` `0.00194` (above range vs `[0.00044, 0.00161]`).
- **Split-count caveat**: 'AUUC > 0 in k/10 splits' counts overlapping splits and is not a significance test.
- **Learner vs response model across splits**: No learner exceeds the response model in more than `4/10` seeds on conversion or `4/10` seeds on visit.
- **Spend break-even cost across 10 splits (point estimates)**: Using margin `0.5` (ASSUMPTION) * spend ATE, the break-even cost per contact has min `$0.1151`, mean `$0.2816`, and max `$0.4022`. Target-all is profitable in `10/10` splits at cost `$0.05` (ASSUMPTION) and in `7/10` splits at cost `$0.25` (ASSUMPTION).
- **Seed AUUC (conversion)**: `Response model` mean `0.00021` (range `[-0.00008, 0.00052]`, > 0 in 8/10); `S-learner` mean `0.00013` (range `[-0.00007, 0.00037]`, > 0 in 9/10, > Response in 2/10); `T-learner` mean `0.00007` (range `[-0.00016, 0.00023]`, > 0 in 8/10, > Response in 3/10); `DR-learner` mean `0.00023` (range `[0.00004, 0.00084]`, > 0 in 10/10, > Response in 4/10).
- **Seed AUUC (visit)**: `Response model` mean `0.00160` (range `[0.00045, 0.00249]`, > 0 in 10/10); `S-learner` mean `0.00168` (range `[0.00087, 0.00243]`, > 0 in 10/10, > Response in 4/10); `T-learner` mean `0.00071` (range `[-0.00043, 0.00201]`, > 0 in 9/10, > Response in 1/10); `DR-learner` mean `0.00100` (range `[0.00044, 0.00161]`, > 0 in 10/10, > Response in 2/10).
- **Arms vs pooled ATE (seed 42)**: conversion: pooled ATE `0.00303` vs mean of arm ATEs `0.00303` (`Mens E-Mail` `0.00469`, CI `[excludes 0]`: `[0.00110, 0.00782]`; `Womens E-Mail` `0.00137`, CI `[includes 0]`: `[-0.00222, 0.00496]`); visit: pooled ATE `0.06430` vs mean of arm ATEs `0.06432` (`Mens E-Mail` `0.07635`, CI `[excludes 0]`: `[0.06421, 0.08894]`; `Womens E-Mail` `0.05230`, CI `[excludes 0]`: `[0.04058, 0.06361]`).
- **Arm split (Mens E-Mail, conversion, Response model)**: AUUC `-0.00003` (95% CI `[-0.00054, 0.00046]`), test ATE `0.00469` (95% CI `[0.00110, 0.00782]`).
- **Arm split (Mens E-Mail, conversion, S-learner)**: AUUC `0.00015` (95% CI `[-0.00032, 0.00075]`), test ATE `0.00469` (95% CI `[0.00110, 0.00782]`).
- **Arm split (Mens E-Mail, visit, Response model)**: AUUC `0.00320` (95% CI `[0.00134, 0.00477]`), test ATE `0.07635` (95% CI `[0.06421, 0.08894]`).
- **Arm split (Mens E-Mail, visit, S-learner)**: AUUC `0.00259` (95% CI `[0.00066, 0.00449]`), test ATE `0.07635` (95% CI `[0.06421, 0.08894]`).
- **Arm split (Womens E-Mail, conversion, Response model)**: AUUC `0.00008` (95% CI `[-0.00041, 0.00052]`), test ATE `0.00137` (95% CI `[-0.00222, 0.00496]`).
- **Arm split (Womens E-Mail, conversion, S-learner)**: AUUC `0.00031` (95% CI `[-0.00019, 0.00091]`), test ATE `0.00137` (95% CI `[-0.00222, 0.00496]`).
- **Arm split (Womens E-Mail, visit, Response model)**: AUUC `0.00409` (95% CI `[0.00254, 0.00556]`), test ATE `0.05230` (95% CI `[0.04058, 0.06361]`).
- **Arm split (Womens E-Mail, visit, S-learner)**: AUUC `0.00318` (95% CI `[0.00145, 0.00496]`), test ATE `0.05230` (95% CI `[0.04058, 0.06361]`).
- **Deciles (1–4 vs 5–10, monotonicity, conversion CIs)**: `S-learner` (conversion): deciles 1–4 mean `0.00381` vs deciles 5–10 mean `0.00251` (not monotone); `S-learner` (visit): deciles 1–4 mean `0.09275` vs deciles 5–10 mean `0.04553` (not monotone); `Response model` (conversion): deciles 1–4 mean `0.00495` vs deciles 5–10 mean `0.00184` (not monotone); `Response model` (visit): deciles 1–4 mean `0.08940` vs deciles 5–10 mean `0.04739` (not monotone); across all 20 conversion deciles, `3` of 20 95% Wald CIs exclude 0 (expected by chance: about 1).
- **Deciles (S-learner, conversion)**: Decile 1 uplift `0.00200` (95% CI `[-0.00895, +0.01295]`), decile 10 uplift `0.00419` (95% CI `[-0.00618, +0.01456]`); peak decile is #4 (`0.00850`), lowest is #5 (`-0.00148`), and `5` of 10 deciles exceed the test ATE (`0.00303`).
- **Deciles (S-learner, visit)**: Decile 1 uplift `0.12595` (95% CI `[+0.09205, +0.15985]`), decile 10 uplift `0.06692` (95% CI `[+0.03345, +0.10039]`); peak decile is #1 (`0.12595`), lowest is #5 (`0.03052`), and `5` of 10 deciles exceed the test ATE (`0.06430`).
- **Deciles (Response model, conversion)**: Decile 1 uplift `0.01178` (95% CI `[+0.00094, +0.02262]`), decile 10 uplift `0.00852` (95% CI `[+0.00121, +0.01584]`); peak decile is #1 (`0.01178`), lowest is #2 (`-0.00264`), and `4` of 10 deciles exceed the test ATE (`0.00303`).
- **Deciles (Response model, visit)**: Decile 1 uplift `0.11325` (95% CI `[+0.07480, +0.15170]`), decile 10 uplift `0.02924` (95% CI `[+0.00809, +0.05039]`); peak decile is #1 (`0.11325`), lowest is #10 (`0.02924`), and `5` of 10 deciles exceed the test ATE (`0.06430`).
