# CPMLP and CPTransformer on Zn-ion and Na-ion

How much of the gap to [Expanded](FadeNet.md) comes from the learning-rate grid?
We kept the ensemble and its validation-selected weights fixed. We varied the
learning rate and the rule for selecting a checkpoint in the two original CP
networks. The six-rate search improved both Zn-ion controls and Na-ion
CPTransformer. Na-ion CPMLP did better with the original search.

### Reproduce the comparison

Run from the repository root. The first command needs only NumPy and pandas.
It makes all selections from the bundled validation curves before reading test
results. Omit `--output_dir` to print the summary without writing files.

```sh
python check_data_scripts/replay_trace_robust.py --output_dir outs/robust-report
```

For a fresh fit, follow the [processed v12 setup](TraceKernel.md#try-it-on-calb).
The data root should contain `ZN-coin/`, `NA-ion/`, `Life labels/` and the
repository's `seen_unseen_labels/`. The CLI calls the Na-ion dataset `NAion`.
Use a new directory for each command. The first trains both models for all
three splits of both datasets. Add `--dataset ZN-coin` or `--dataset NAion`
to fit one dataset.

```sh
python train_trace_robust.py --root_path ./dataset --output_dir outs/robust
python check_data_scripts/replay_trace_robust.py --refit outs/robust --output_dir outs/robust-check
```

The trainer checks the [input hashes](TraceInputs.csv) for each split.
It writes `validation.npz`, `selection.csv` and the selected checkpoints before
requesting test data. After scoring, it saves `test.csv`. The strict refit check
compares all validation arrays, selected configurations, weight hashes, cell
IDs, prefix counts, hits and error sums. Exact weight hashes depend on the
environment. The reference run used an RTX 4060 Laptop GPU with TF32 and
PyTorch 2.11.0+cu128. On other hardware, replace `--refit` with `--local`
to report the new CP scores against the same published Expanded predictions.
This mode checks local selections, checkpoint files and test cell identities.
It does not certify numerical agreement with the published CP fits.
For a fresh fit of Expanded, see the
[separate training commands](FadeNet.md#train-and-check-the-comparison).

The report contains `summary.csv`, `per_seed.csv`, `effects.csv`, `selection.csv`,
`stability.csv` and `omissions.csv`. In `effects.csv`, signed differences are the
first method minus the second. Relative MAPE reduction divides the decrease
by the second method's MAPE. Accuracy differences use percentage points.

### Test results

Each entry gives **MAPE (fraction) / 15%-Acc**. Each split has equal weight.
The primary comparison changes only the selection rule on the original four
rates. Both six-rate rules are secondary analyses. We report all five rules
without choosing a winner on test data.

| Selection rule | Zn-ion CPMLP | Zn-ion CPTransformer | Na-ion CPMLP | Na-ion CPTransformer |
| --- | ---: | ---: | ---: | ---: |
| `original4` | 0.6462 / 21.84% | 0.5206 / 24.64% | 0.2778 / 34.60% | 0.3257 / 12.67% |
| `rate4` | 0.6462 / 21.84% | 0.5397 / 23.71% | 0.3067 / 28.40% | 0.3275 / 12.67% |
| `joint4` | 0.6462 / 21.84% | 0.5397 / 23.71% | 0.3067 / 28.40% | 0.3220 / 18.40% |
| `mean6` | 0.5500 / 25.75% | 0.4121 / 35.88% | 0.2999 / 29.40% | 0.2943 / 31.07% |
| `joint6` | 0.5500 / 25.75% | 0.4121 / 35.88% | 0.2970 / 31.33% | 0.2926 / 37.47% |

For `joint4` versus `original4`, all four paired MAPE intervals include zero.
On Zn-ion, `mean6` and `joint6` selected identical checkpoints for both networks
on every split. The wider grid accounts for the improvement there.

These are the learning rates and epochs selected by `joint6` on validation.

| Test set | Model | Seed 42 | Seed 2021 | Seed 2024 |
| --- | --- | ---: | ---: | ---: |
| Zn-ion | CPMLP | 5e-5 / 25 | 2e-4 / 27 | 1e-4 / 21 |
| Zn-ion | CPTransformer | 2e-4 / 16 | 2e-4 / 12 | 1e-4 / 19 |
| Na-ion | CPMLP | 5e-4 / 11 | 2e-4 / 6 | 5e-4 / 14 |
| Na-ion | CPTransformer | 1e-4 / 4 | 1e-4 / 2 | 2e-4 / 11 |

### Fixed ensemble versus the six-rate controls

Expanded scored **0.2753 / 58.09%** on Zn-ion and **0.2066 / 44.20%** on Na-ion.
The table reports Expanded minus each `joint6` control with paired 95% intervals.
A negative MAPE difference and a positive accuracy difference favor Expanded.
All differences use unrounded scores.

| Test set | Control | MAPE reduction | Δ MAPE [95% CI] | Δ 15%-Acc, pp [95% CI] |
| --- | --- | ---: | ---: | ---: |
| Zn-ion | CPMLP | 49.95% | −0.2747 [−0.4980, −0.1024] | +32.33 [+21.48, +43.35] |
| Zn-ion | CPTransformer | 33.20% | −0.1368 [−0.1939, −0.0843] | +22.21 [+11.34, +33.52] |
| Na-ion | CPMLP | 30.43% | −0.0904 [−0.1396, −0.0244] | +12.87 [−8.27, +34.03] |
| Na-ion | CPTransformer | 29.39% | −0.0860 [−0.1281, −0.0310] | +6.73 [−10.11, +25.19] |

Na-ion has ten distinct test cells across splits. Both accuracy intervals cross
zero. On split 42, CPTransformer reached 39.20% accuracy and Expanded reached
38.40%. The mean advantage in accuracy does not hold on every split.

### Selection and stability

The [trainer](../train_trace_robust.py) runs 72 fits. For each of seeds 42,
2021 and 2024, each dataset and each CP model it trains six times from scratch.
Each seed defines a different split. Cells can change roles between splits,
so selection uses only the corresponding validation set. The architecture,
batch size, dropout, Adam optimizer and training-only target scaling follow
the [four-rate controls](FadeNet.md#refit-cpmlp-and-cptransformer).

The four rates are 5e-5, 5e-4, 1e-3 and 5e-3. The wider grid adds 1e-4 and
2e-4. At each epoch we compute each validation cell's mean absolute percentage
error over its 100 prefixes. There are 20 validation cells per Zn-ion split
and six per Na-ion split. Each rate stops after five consecutive epochs
without improvement, counting from epoch six, with a limit of 100 epochs.
An equal minimum resets patience.

The [selection code](../models/TraceRobust.py) compares a candidate on the
full validation set and after dropping each validation cell in turn. Within
each scenario, regret is the candidate's mean MAPE minus the lowest mean
MAPE in the same candidate pool. The minimax rules select the candidate with
the smallest worst regret. Ties favor lower full-set MAPE, then a smaller
rate, then a later epoch.

| Rule | Eligible checkpoints | Criterion |
| --- | --- | --- |
| `original4` | All epochs through each of the four stops | Mean validation MAPE |
| `rate4` | One minimum-mean epoch per original rate | Minimax regret |
| `joint4` | Same pool as `original4` | Minimax regret |
| `mean6` | All epochs through each of the six stops | Mean validation MAPE |
| `joint6` | Same pool as `mean6` | Minimax regret |

A separate stability check removes one whole validation cell, recomputes
stopping and selection on the remaining cells, then scores the omitted cell.
The trainer retains extra epochs only as needed for those checks. Each
selection sees checkpoints only through its own stop. The 780 omissions
overlap and cannot be treated as independent test runs.

On Zn-ion, switching from `original4` to `joint4` reduced rate changes from
17 to 13 out of 120 omissions, but rate-or-epoch changes rose from 31 to 42.
On Na-ion those counts went from 15 to 11 and from 26 to 25 out of 36.
A more stable rate can still lead to a different checkpoint.

### Paired evaluation and scope

The [CPU replay](../check_data_scripts/replay_trace_robust.py) reads 72
epoch-by-cell error arrays from [TraceRobustVal.npz](TraceRobustVal.npz),
keyed by `dataset_seed_model_rate`. It checks 60 [choices](TraceRobustChoices.csv)
that share 27 distinct checkpoints, then joins [CP totals](TraceRobustTest.csv)
to [Expanded](TraceResults.csv) by dataset, anonymous cell ID, seed and prefix
count. The archived results contain no raw charge curves.

15%-Acc counts absolute relative errors at or below 0.15. The
[bootstrap](../check_data_scripts/trace_intervals.py) resamples whole test cells
jointly across all their prefixes, methods and split appearances. Zn-ion has
19, 20 and 20 test cells across splits, with 49 distinct cells. Na-ion has
five per split. Of 10,000 paired draws, all Zn-ion draws and 9,972 Na-ion draws
included every split. The intervals use the 2.5th and 97.5th percentiles of
these draws, conditional on the fitted models.

These test sets had already been examined during development. The processed
v12 loader keeps labelled lifetimes above 100 cycles. At prefix k, inputs
cover the first k completed processed cycles. Some source datasets use
retrospective cleaning. These results cannot establish prospective performance
for early failures or a live raw stream.
