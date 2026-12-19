# FadeNet and the expanded ensemble on BatteryLife v12

[Setup and CPU baselines](TraceKernel.md) · [Evaluation script](../evaluate_trace.py)

### Train and check the comparison

Use the [processed v12 layout](TraceKernel.md#try-it-on-calb) and run from the repository root.
Use a new directory for each run. These commands fit the two controls and the 14-candidate
ensemble on the same Li-ion splits.

~~~sh
python train_trace_cp.py --dataset MIX_large --output_dir outs/li-cp
python evaluate_trace.py --dataset MIX_large --expanded --output_dir outs/li-expanded
python check_data_scripts/verify_trace.py outs/li-cp outs/li-expanded
~~~

Replace `MIX_large` with `ZN-coin`, `NAion` or `CALB` and change the output directories
for the other comparisons. Add `--root_path /path/to/data` to either training command
for a different data root. The loader needs write access to build `total_MICH` for
Li-ion unless it already exists. Use `--fade` for FadeNet alone or `--ensemble`
for the [nine CPU candidates and optional checkpoints](TraceKernel.md#optional-cp-checkpoints).

**Omit `--seed` to reproduce the tables.** On Li-ion, a single Expanded run selects its
own configuration. The three-run command makes those choices once on seed 2021
validation. Each neural fit selects its own stopping epoch. A single run on a
rotating dataset also numbers a smaller set of test cells.

Both runners write `validation.json` before scoring test data, followed by `test.csv`.
The CSV contains sums of absolute percentage errors (fractions) and hit counts per
cell and seed. Anonymous IDs start at 1 in the sorted union of eligible test
filenames for the requested runs. The verifier checks the three-seed cell IDs,
prefix counts, hits and error sums against [TraceResults.csv](TraceResults.csv).
It allows an absolute tolerance of 1e-5 on each sum because the archived Retrieval
outputs were saved as decimal float32 values.

### Refit CPMLP and CPTransformer

The tables here use the original four-rate search. The
[Zn-ion and Na-ion follow-up](TraceRobust.md) compares five selection rules,
including two on a wider grid, against the same Expanded predictions.

[train_trace_cp.py](../train_trace_cp.py) trains both original network classes.
The default refits use the rates selected from the [recorded validation grid](TraceControls.csv).
To repeat the full search, use `--rates search`. To train one model, add
`--model CPMLP` or `--model CPTransformer`.

~~~sh
python train_trace_cp.py --dataset NAion --rates search --output_dir outs/na-grid
python check_data_scripts/verify_trace.py outs/na-grid
~~~

Each trial starts from the same seed within a split. The model sees voltage, current
and capacity through the completed cycle k. Later inputs are zeroed. The raw controls
use Adam and MSE on cell lifetimes standardized with training-cell statistics. The
loop drops the last incomplete batch. Validation MAPE in cycles selects an epoch,
with a cap of 100 epochs and a stop after five consecutive misses counted from epoch 6.
Equal minima retain the later checkpoint. Rates are 5e-5, 5e-4, 1e-3 and 5e-3.
A tie between rates retains the smaller rate.

On Li-ion the search uses seed 2021 validation, then refits seeds 42 and 2024 at
the selected rate. The other datasets select separately for each split. In total
the grid contains 80 fits and four additional fixed-rate Li-ion refits.
The runner saves each winning `args.json` and `model.safetensors` under
`<output_dir>/<model>_<seed>/`. The [ensemble runner](TraceKernel.md#optional-cp-checkpoints)
can read these directories directly. CPMLP-adapted in Expanded has its own search
over four transformations at a fixed 5e-5 rate.

The [architectures](Selected_hyperparameters.md) use the authors' two-process
global batch on a single device. The reference runs used an RTX 4060 Laptop GPU,
PyTorch 2.11.0+cu128, NumPy 1.26.4 and scikit-learn 1.4.2, with TF32, fused Adam
and CUDA graphs. The repository pins PyTorch 2.4.1. Different kernels, devices or
batch orders can change a checkpoint or a hit near the 15% boundary.
The verifier checks strict reproducibility of the recorded CP runs, including
the selected tensor hashes, epochs and [input hashes](TraceInputs.csv).
Input hashes cover the ordered curves, EOL and lengths in contiguous little-endian
float32, float64 and int64 arrays. Tensor hashes cover sorted parameter names and
their contiguous bytes. No weights or battery curves are bundled.

### Check the published calculations without retraining

~~~sh
python check_data_scripts/trace_intervals.py
python check_data_scripts/trace_intervals.py --li-sensitivity
python check_data_scripts/trace_intervals.py --shared-rate
~~~

These commands only require NumPy, pandas and the bundled tables. To verify the
exclusion list against the v12 labels, add `--root_path ./dataset` to the second command.

## FadeNet

Each input is a prefix of completed charge/discharge curves. Features include capacity
at voltage thresholds, voltage at fixed capacity fractions, charge/discharge gaps,
and changes between the first and most recent five observed cycles. Training cells
supply the feature means and standard deviations. The 96–48 MLP uses SiLU activations.
All six variants use the same initialization and batches for a given seed.

- **direct** predicts total life. **remaining** adds the observed age k to a positive remaining lifetime.
- **rate** predicts a positive effective fade rate r. Total life is k + m / r, where
  m = clip(Q_recent / max(Q_initial, 0.05) − 0.80, 0.03, 0.50). The capacity means
  use up to five complete cycles each. This is a proxy for the available margin.
  The supplied BatteryLife label still defines end of life, including on CALB.
- **physics**, **consistent** and **both** extend rate with optional losses on observations
  j and k of one training cell, where j = max(1, k − 10). The first penalizes
  m(k) − m(j) + (k − j) × (r(k) + r(j)) / 2. The second penalizes disagreement
  in log total life. Both losses use only training observations.

Validation MAPE chooses the checkpoint and variant. The Li-ion winner used
remaining life without either penalty. A lower error for the full model family
does not establish an independent benefit from either penalty.

## Expanded ensemble

The expanded pool keeps the nine CPU predictors and adds five candidates.
The runner reports all candidates and the two mixtures. **Segmented** is the
expanded result in the comparison. A zero weight is allowed for every candidate.

| Candidate | Estimate |
| --- | --- |
| Profile | Validation choice among four forest formulations with two aggregations each, and a profile-neighbor estimator. |
| Retrieval | An age-conditioned network weights distances between prefix curves. Training excludes each query from its reference set. |
| Posterior | A distribution over training lifetimes from shared tree leaves. Select a readout by validation MAPE + 0.12 × (1 − 15%-Acc). |
| CPMLP-adapted | Fit the original CPMLP at 5e-5. Select raw or standardized input channels and linear or log EOL. Channel statistics use observed training cycles only. |
| FadeNet | Select one of the six variants above. |

The CPU runs use two Torch threads. CPMLP uses one CUDA device when available
and falls back to CPU. The full Li-ion command fits six CPMLP networks, so runtime
can be substantially higher than for the CPU baselines. No checkpoints are required.
Hardware and PyTorch versions can affect checkpoint selection.

The following choices are in seed order 42 / 2021 / 2024. The fixed Li-ion split
reuses validation choices and weights from 2021. All networks still select their
own stopping epoch on validation. A single-seed command on Li-ion makes its
own choices, so omit the seed for the three-run comparison.

| Dataset | FadeNet head / loss | CPMLP transform |
| --- | ---: | ---: |
| Li-ion | remaining / remaining / remaining | scaled_log / scaled_log / scaled_log |
| Zn-ion | both / consistent / physics | scaled / scaled_log / scaled_log |
| Na-ion | consistent / consistent / physics | scaled_log / scaled / scaled_log |
| CALB | both / physics / direct | scaled / scaled_log / log |

<details>
<summary>Segmented weights by split</summary>

| Dataset | Seed | Cycles 1–10 | 11–30 | 31–100 |
| --- | ---: | ---: | ---: | ---: |
| Li-ion | all | WeightedMedianET 13%, Profile 16%, Retrieval 9%, CPMLP-adapted 27%, FadeNet 35% | Profile 23%, Retrieval 14%, CPMLP-adapted 16%, FadeNet 47% | Profile 31%, Retrieval 16%, FadeNet 53% |
| Zn-ion | 42 | Voltage 4%, MedianET 20%, Profile 1%, CPMLP-adapted 4%, FadeNet 71% | MedianET 25%, CPMLP-adapted 13%, FadeNet 62% | Retrieval 23%, CPMLP-adapted 24%, FadeNet 53% |
| Zn-ion | 2021 | Capacity 31%, Profile 47%, Retrieval 22% | Capacity 18%, Profile 24%, Retrieval 18%, Posterior 34%, FadeNet 6% | Trace-Nearest 9%, Voltage 3%, Profile 86%, Posterior 2% |
| Zn-ion | 2024 | Retrieval 63%, FadeNet 37% | FadeNet 100% | FadeNet 100% |
| Na-ion | 42 | FadeNet 100% | FadeNet 100% | FadeNet 100% |
| Na-ion | 2021 | Profile 34%, CPMLP-adapted 66% | Profile 89%, CPMLP-adapted 11% | Voltage 8%, Capacity 29%, Retrieval 63% |
| Na-ion | 2024 | Voltage 3%, FadeNet 97% | Capacity 2%, FadeNet 98% | Capacity 11%, FadeNet 89% |
| CALB | 42 | ExtraTrees 66%, LogET 4%, Profile 19%, FadeNet 11% | ExtraTrees 80%, LogET 8%, Profile 8%, FadeNet 4% | Trace-Nearest 4%, ExtraTrees 46%, LogET 18%, Profile 14%, FadeNet 18% |
| CALB | 2021 | Trace-Kernel 1%, MedianET 99% | Trace-Nearest 99%, Current 1% | Trace-Nearest 20%, CPMLP-adapted 80% |
| CALB | 2024 | Profile 64%, Posterior 36% | Trace-Nearest 19%, Profile 50%, CPMLP-adapted 31% | Trace-Nearest 31%, Profile 40%, CPMLP-adapted 29% |

</details>

## Matched test results

**Expanded had lower mean MAPE and higher mean 15%-Acc than the two individual CP controls on all four processed v12 datasets.** On Zn-ion, FadeNet alone led the five methods below on both metrics. On CALB, Segmented CPU had the lowest MAPE.

**Scope.** The loader keeps labelled cells with EOL above 100 cycles. At k the models see the first k completed, processed cycles. Some original source scripts use later measurements when cleaning earlier records. The results describe this benchmark and exclude early failures. They cannot establish performance on a live raw stream or in a new laboratory.

Each entry shows **MAPE ↓ / 15%-Acc ↑** over the same prefixes for seeds 42, 2021 and 2024.

| v12 test | CPMLP | CPTransformer | Segmented CPU | FadeNet | Expanded |
| --- | ---: | ---: | ---: | ---: | ---: |
| Li-ion | 0.1892 / 59.54% | 0.1763 / 60.56% | 0.1561 / 66.18% | 0.1617 / 61.76% | **0.1491** / **66.28%** |
| Zn-ion | 0.6462 / 21.84% | 0.5206 / 24.64% | 0.3452 / 43.99% | **0.2658** / **60.52%** | 0.2753 / 58.09% |
| Na-ion | 0.2778 / 34.60% | 0.3257 / 12.67% | 0.2625 / 32.00% | **0.1696** / 43.73% | 0.2066 / **44.20%** |
| CALB | 0.1477 / 65.78% | 0.1411 / 67.86% | **0.1324** / 69.94% | 0.1871 / 64.37% | 0.1338 / **72.42%** |

The CPMLP and CPTransformer scores come from local reruns with validation-selected learning rates on processed v12. The published v4 leaderboard is unchanged. For Li-ion the fixed split has 158 test cells. The rotating Zn-ion, Na-ion and CALB splits cover 49, 10 and 11 distinct test cells in total. The same cell may occur in multiple runs.

On Li-ion the previous Global blend with both CP networks scored 0.15277 / 68.37%. The MAPE difference was −0.00366 [−0.01807, +0.00910] and the 15%-Acc difference was −2.09 pp [−5.84, +1.65] (Expanded minus Global). Both intervals include zero, as do both comparisons against Segmented CPU. The lead over individual CP networks does not extend to every ensemble.

### Li-ion sensitivity

The [loader](../data_provider/data_loader.py) requires a known lifetime above 100 cycles.
Of 843 assigned cells, six had missing labels and 14 had EOL at or before cycle 100.
The remaining 503 train, 162 validation and 158 test cells each contribute 100 prefixes.
At k, features use only the first k **processed, completed** cycles. The benchmark
excludes early failures and cannot establish performance during an unfinished cycle.

Some source scripts use later measurements to decide which earlier records to keep
or replace. [RWTH](../process_scripts/preprocess_RWTH.py#L200-L208) checks a forward
median. [CALCE](../process_scripts/preprocess_CALCE.py#L87-L99) uses a centered filter
and a threshold from the full series. Other examples include
[HNEI](../process_scripts/preprocess_HNEI.py#L97-L170),
[MICH_EXP](../process_scripts/preprocess_MICH_EXP.py#L129-L199),
[SNL](../process_scripts/preprocess_SNL.py#L166-L199) and
[UL_PUR](../process_scripts/preprocess_UL_PUR.py#L103-L165).

For a post hoc sensitivity check we omitted every test cell from those sources.
The 24 exclusions comprise SNL (10), RWTH (9), CALCE (2), HNEI (2) and MICH_EXP (1).
UL_PUR had no test cells. Source membership flags a possible dependency. We do not
know which individual curves changed during the release build.

| Li-ion test set | CPMLP | CPTransformer | Expanded |
| --- | ---: | ---: | ---: |
| All 158 cells | 0.18921 / 59.54% | 0.17630 / 60.56% | 0.14911 / 66.28% |
| Remaining 134 cells | 0.18233 / 60.19% | 0.17397 / 60.47% | 0.14864 / 67.18% |

The second row reuses the same fitted models, validation choices and weights.
It covers 40,200 predictions across seeds. Expanded minus CPTransformer was
−0.02533 MAPE [−0.04188, −0.00868] and +6.72 pp [+1.27, +12.23].
Against CPMLP the differences were −0.03369 [−0.05349, −0.01470] and
+7.00 pp [+0.84, +12.97]. Training still includes retrospectively processed sources.
Confirming raw-stream causality would require rebuilding every split from prefixes of raw signals.

At k = 100 the nearest training curve for every Li-ion test cell came from the
same source, identified by filename prefix. Testing transfer to new laboratories
would require holding out whole sources. The same test cells were examined in earlier
experiments. The paired intervals condition on the trained models and fixed splits.

### Sensitivity to a common learning rate

The [training guide](Model_training.md#zn-ion) averages validation performance over
three runs on rotating splits. Some cells in one validation set occur in another
test set. Our main comparison uses split-specific selection. The following diagnostic
applies the mean-validation rule only to the CP learning rates. Expanded retains
its split-specific choices and weights. Only two seed-2021 CPTransformer fits change.

| Dataset | Shared rate | CPTransformer | Expanded | Δ MAPE [95% CI] | Δ 15%-Acc, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zn-ion | 0.005 | 0.43294 / 27.11% | 0.27526 / 58.09% | −0.15768 [−0.31311, +0.02974] | +30.98 [+13.30, +47.82] |
| Na-ion | 5e-5 | 0.28153 / 26.00% | 0.20661 / 44.20% | −0.07492 [−0.11950, −0.02665] | +18.20 [−4.03, +40.56] |

The differences are Expanded minus CPTransformer. The interval includes zero for
Zn-ion MAPE and Na-ion accuracy under this rule. Use `--rates shared` in the
training script to refit at the common rates from the recorded validation grid.
The interval script reads the [changed per-cell scores](TraceShared.csv).

### Relative gains and paired intervals

MAPE reduction = 100 × (1 − model / reference). Relative accuracy gain = 100 × (model / reference − 1). Both use unrounded three-run means. The paired columns give model minus reference in MAPE units and percentage points (pp). Negative Δ MAPE and positive Δ 15%-Acc favor the proposed model.

The 95% percentile intervals use 10,000 paired resamples of distinct test cells within each dataset. A cell carries all its prefixes and seed memberships together. Each seed retains equal weight. Draws with an empty split were omitted (28 on Na-ion and 42 on CALB). The intervals condition on the trained models and splits. They are marginal, with no adjustment for multiple comparisons. The same test cells have been evaluated during earlier experiments.

#### Compared with CPMLP

| Dataset | Model | MAPE reduction | 15%-Acc gain | Δ MAPE [95% CI] | Δ 15%-Acc, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Li-ion | FadeNet | +14.56% | +3.73% | −0.0276 [−0.0536, −0.0048] | +2.22 [−3.68, +8.20] |
| Li-ion | Expanded | +21.20% | +11.33% | −0.0401 [−0.0640, −0.0195] | +6.74 [+1.39, +12.09] |
| Zn-ion | FadeNet | +58.87% | +177.12% | −0.3804 [−0.5851, −0.1980] | +38.68 [+27.22, +50.02] |
| Zn-ion | Expanded | +57.40% | +165.99% | −0.3709 [−0.5691, −0.1991] | +36.25 [+25.48, +47.08] |
| Na-ion | FadeNet | +38.95% | +26.40% | −0.1082 [−0.1627, −0.0342] | +9.13 [−9.76, +27.24] |
| Na-ion | Expanded | +25.63% | +27.75% | −0.0712 [−0.1172, −0.0123] | +9.60 [−10.73, +29.41] |
| CALB | FadeNet | −26.67% | −2.14% | +0.0394 [−0.0418, +0.1573] | −1.41 [−18.81, +13.48] |
| CALB | Expanded | +9.43% | +10.10% | −0.0139 [−0.0673, +0.0678] | +6.64 [−14.94, +26.26] |

#### Compared with CPTransformer

| Dataset | Model | MAPE reduction | 15%-Acc gain | Δ MAPE [95% CI] | Δ 15%-Acc, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Li-ion | FadeNet | +8.31% | +1.98% | −0.0146 [−0.0360, +0.0055] | +1.20 [−4.54, +7.00] |
| Li-ion | Expanded | +15.42% | +9.44% | −0.0272 [−0.0450, −0.0107] | +5.72 [+0.81, +10.72] |
| Zn-ion | FadeNet | +48.94% | +145.61% | −0.2548 [−0.4073, −0.0875] | +35.88 [+19.81, +51.51] |
| Zn-ion | Expanded | +47.13% | +135.76% | −0.2453 [−0.3928, −0.0837] | +33.45 [+17.05, +48.79] |
| Na-ion | FadeNet | +47.93% | +245.26% | −0.1561 [−0.2241, −0.0807] | +31.07 [+7.30, +59.38] |
| Na-ion | Expanded | +36.56% | +248.95% | −0.1191 [−0.1661, −0.0646] | +31.53 [+7.09, +61.01] |
| CALB | FadeNet | −32.62% | −5.14% | +0.0460 [−0.0514, +0.1776] | −3.49 [−23.61, +15.16] |
| CALB | Expanded | +5.17% | +6.72% | −0.0073 [−0.0795, +0.0884] | +4.56 [−16.67, +23.26] |

The paired intervals favor Expanded on both metrics against both CP networks on Li-ion and Zn-ion. On Na-ion the accuracy interval against CPMLP crosses zero. All four Expanded contrasts on CALB include zero. Some CPTransformer runs on Zn-ion and Na-ion produced nearly constant estimates, which inflates relative gains. A stronger preprocessing control appears below.

#### Expanded compared with Segmented CPU

| Dataset | MAPE reduction | 15%-Acc gain | Δ MAPE [95% CI] | Δ 15%-Acc, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Li-ion | +4.50% | +0.16% | −0.0070 [−0.0208, +0.0056] | +0.11 [−3.85, +4.17] |
| Zn-ion | +20.27% | +32.06% | −0.0700 [−0.1351, −0.0218] | +14.10 [+5.66, +22.75] |
| Na-ion | +21.29% | +38.12% | −0.0559 [−0.0888, −0.0173] | +12.20 [−3.14, +29.17] |
| CALB | −1.02% | +3.55% | +0.0014 [−0.0373, +0.0340] | +2.49 [+0.00, +7.17] |

#### CPMLP preprocessing control

The transformed CPMLP in Expanded keeps the architecture and a learning rate of 5e-5. Validation chooses among the original input, training-only channel standardization, a log-life target and both transformations. Each row compares Expanded with this adapted network.

| Dataset | Adapted CPMLP | Expanded | MAPE reduction | 15%-Acc gain | Δ MAPE [95% CI] | Δ 15%-Acc, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Li-ion | 0.1680 / 63.59% | 0.1491 / 66.28% | +11.25% | +4.23% | −0.0189 [−0.0330, −0.0066] | +2.69 [−1.44, +6.87] |
| Zn-ion | 0.3652 / 46.85% | 0.2753 / 58.09% | +24.63% | +23.97% | −0.0900 [−0.1500, −0.0303] | +11.23 [+1.71, +20.62] |
| Na-ion | 0.2925 / 26.33% | 0.2066 / 44.20% | +29.35% | +67.85% | −0.0858 [−0.1318, −0.0384] | +17.87 [−3.14, +43.48] |
| CALB | 0.1420 / 71.21% | 0.1338 / 72.42% | +5.77% | +1.70% | −0.0082 [−0.0642, +0.0743] | +1.21 [−17.12, +18.08] |

On Zn-ion, separately crossing the four transforms with all four learning rates gave 0.3851 / 40.74%. Only seed 2021 changed. Validation MAPE improved from 0.3159 to 0.2786 while test MAPE rose from 0.3802 to 0.4398. The stronger fixed-rate control remains visible above.

<details>
<summary>Model means with marginal 95% intervals</summary>

| Dataset | Model | MAPE [95% CI] | 15%-Acc, % [95% CI] |
| --- | ---: | ---: | ---: |
| Li-ion | CPMLP | 0.1892 [0.1565, 0.2270] | 59.54 [53.33, 65.77] |
| Li-ion | CPTransformer | 0.1763 [0.1466, 0.2102] | 60.56 [54.15, 66.80] |
| Li-ion | SegmentedCPU | 0.1561 [0.1262, 0.1912] | 66.18 [59.26, 72.90] |
| Li-ion | AdaptedCPMLP | 0.1680 [0.1389, 0.2009] | 63.59 [57.21, 69.87] |
| Li-ion | FadeNet | 0.1617 [0.1382, 0.1886] | 61.76 [55.72, 67.67] |
| Li-ion | Expanded | 0.1491 [0.1243, 0.1773] | 66.28 [59.76, 72.57] |
| Zn-ion | CPMLP | 0.6462 [0.4755, 0.8388] | 21.84 [16.00, 28.17] |
| Zn-ion | CPTransformer | 0.5206 [0.4061, 0.6449] | 24.64 [14.04, 36.55] |
| Zn-ion | SegmentedCPU | 0.3452 [0.2048, 0.5302] | 43.99 [32.86, 55.11] |
| Zn-ion | AdaptedCPMLP | 0.3652 [0.2133, 0.5788] | 46.85 [36.70, 57.36] |
| Zn-ion | FadeNet | 0.2658 [0.1366, 0.4650] | 60.52 [48.59, 71.55] |
| Zn-ion | Expanded | 0.2753 [0.1496, 0.4652] | 58.09 [46.21, 69.38] |
| Na-ion | CPMLP | 0.2778 [0.1521, 0.3753] | 34.60 [9.43, 67.88] |
| Na-ion | CPTransformer | 0.3257 [0.2026, 0.4175] | 12.67 [0.00, 29.38] |
| Na-ion | SegmentedCPU | 0.2625 [0.1537, 0.3473] | 32.00 [10.82, 61.40] |
| Na-ion | AdaptedCPMLP | 0.2925 [0.1765, 0.3821] | 26.33 [3.98, 57.02] |
| Na-ion | FadeNet | 0.1696 [0.1027, 0.2257] | 43.73 [18.59, 75.16] |
| Na-ion | Expanded | 0.2066 [0.1196, 0.2727] | 44.20 [18.63, 76.24] |
| CALB | CPMLP | 0.1477 [0.0614, 0.2578] | 65.78 [37.28, 92.29] |
| CALB | CPTransformer | 0.1411 [0.0523, 0.2360] | 67.86 [36.89, 97.39] |
| CALB | SegmentedCPU | 0.1324 [0.0548, 0.2156] | 69.94 [36.61, 97.48] |
| CALB | AdaptedCPMLP | 0.1420 [0.0522, 0.2596] | 71.21 [40.15, 97.09] |
| CALB | FadeNet | 0.1871 [0.0683, 0.3112] | 64.37 [39.40, 88.33] |
| CALB | Expanded | 0.1338 [0.0448, 0.2350] | 72.42 [38.74, 99.33] |

</details>
