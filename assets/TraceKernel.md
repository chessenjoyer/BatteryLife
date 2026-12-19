# TraceKernel and validation ensembles

TraceKernel predicts total cycle life from the first k processed cycles of a cell.
The default evaluation runs on CPU and uses BatteryLife's loader, split lists and life labels.
See [FadeNet and the expanded ensemble](FadeNet.md) for the additional training modes
and matched v12 results, including the cell-level confidence intervals.

## Try it on CALB

After [installation](../README.md#quick-start), download just `CALB.zip` and
`Life labels.zip` from [processed v12](https://zenodo.org/records/21149533).
Extract them under `dataset/` alongside the existing `seen_unseen_labels/` directory.
Run either command from the repository root.

```sh
python evaluate_trace.py --dataset CALB
sh ./train_eval_scripts/TraceKernel.sh CALB
```

The first command evaluates the trace models. The second also fits the forests and ensembles.
For seeds 42, 2021 and 2024, the CALB test sets contain 497, 497 and 496 prefixes.
The mean test scores for Trace-Kernel should be 0.122038 MAPE and 0.691973 15%-Acc.

You can replace `CALB` with `NAion`, `ZN-coin` or `MIX_large`. For data outside
`./dataset`, pass the dataset root as the second shell argument. It should contain the
processed cell folders, `Life labels` and the repository's `seen_unseen_labels` directory.

## Models

At cycle k, Trace-Kernel compares the first k voltage, current and capacity
curves with equally long training histories. It averages
training lifetimes with weights proportional to `exp(-distance / bandwidth)`. Distance is
the sum of squared differences divided by k. Bandwidth is 0.65 times the nearest distance,
with a floor of 1e-10. Trace-Nearest uses 0.03. Three controls use one channel each.

The forests use charge and discharge summaries, averages through k and changes from the first
cycle. ExtraTrees predicts lifetime directly. LogET, MedianET and WeightedMedianET aggregate
the same log-lifetime forest by geometric mean, median and inverse-lifetime weighted median.

## How weights are selected

- **Global** uses the same weights throughout the first 100 cycles.
- **Segmented** fits separate weights for cycles 1–10, 11–30 and 31–100.

Start with the model with the lowest validation MAPE. At each step transfer integer percentage
points between two models to reduce MAPE. Stop when no transfer improves the score.
Each mixture has at most five nonzero weights.

The script prints the weights before evaluating the test sets.

- CALB, Na-ion and Zn-ion change the split with each seed. The script fits
  weights separately on each split's validation cells. Pooling validation labels
  would expose test cells from other splits. On v12 this affects 3 of 11 distinct
  test cells for CALB, 3 of 10 for Na-ion and 15 of 49 for Zn-ion.
- Li-ion (`MIX_large`) uses the same split for all three seeds. Following the
  [training tutorial](Model_training.md), weights are fitted on validation with
  seed 2021 and reused across seeds. With `--seed`, fitting and evaluation both
  use that seed.

## Evaluation

Each observed prefix counts once. The loader keeps labelled cells whose lifetime exceeds
100 cycles. A CALB cell may have only 99 observed prefixes. The models use only the first
k processed cycles for a prediction at k. This check covers the model inputs and does
not establish how the original raw data were curated.
MAPE and 15%-Acc are fractions. The report gives the mean and population standard deviation
over seeds 42, 2021 and 2024. The following test means use [processed v12](https://zenodo.org/records/21149533).
The [capacity processing](Version10_Update_Details.md) and [CALB life labels](Version11_Update_Details.md)
changed after the original benchmark.

| Model | Li-ion | CALB | Zn-ion | Na-ion |
| --- | --- | --- | --- | --- |
| Trace-Kernel | 0.2053 / 0.5212 | 0.1220 / 0.6920 | 0.7865 / 0.1911 | 0.2774 / 0.3833 |
| Global | 0.1560 / 0.6631 | 0.1387 / 0.6926 | 0.3408 / 0.4575 | 0.2650 / 0.2607 |
| Segmented | 0.1561 / 0.6618 | 0.1324 / 0.6994 | 0.3452 / 0.4399 | 0.2625 / 0.3200 |

Entries are MAPE / 15%-Acc. Each split has five test cells for CALB and Na-ion
and 19 or 20 for Zn-ion. Run `sh train_eval_scripts/TraceKernel.sh MIX_large` with the full
Li-ion data to evaluate 503 training cells, 162 validation cells and 158 test cells.
Each test cell contributes 100 prefixes.

On Li-ion, the global blend used 72% LogET and 28% WeightedMedianET. The segmented
blend also used trace matching through cycle 30. Its validation MAPE was 0.22087
versus 0.22093 for Global. On test, the order reversed by about 0.0001 MAPE.

On CALB, Trace-Kernel had lower MAPE than either ensemble. Segmented had the
highest 15%-Acc of the three methods shown.
These estimates apply to the benchmark's eligible cells. Trace-Kernel cannot extrapolate
beyond the range of its training lifetimes.

## Optional CP checkpoints

To reproduce the v12 controls, [train CPMLP and CPTransformer](FadeNet.md#refit-cpmlp-and-cptransformer)
with `python train_trace_cp.py --dataset MIX_large --output_dir checkpoints`.
You can also add compatible [existing checkpoints](Model_training.md) to the same
validation search. Each directory must contain `args.json` and
`model.safetensors` from the corresponding run. Use the same processed data release
and split for training and evaluation. The runner checks the model, split name, seed
and input dimensions. The checkpoint metadata does not identify the data release.

```sh
python evaluate_trace.py --dataset MIX_large --ensemble --seed 42 \
  --cpmlp checkpoints/CPMLP_42 --cptransformer checkpoints/CPTransformer_42
python evaluate_trace.py --dataset MIX_large --ensemble \
  --cpmlp 'checkpoints/CPMLP_{seed}' --cptransformer 'checkpoints/CPTransformer_{seed}'
```

Replace the example paths with your own run directories. No checkpoints are bundled.
The first command fits and scores seed 42 only. The second loads matching
CPMLP and CPTransformer checkpoints for seeds 42, 2021 and 2024. It fits weights
once on the Li-ion validation cells using seed 2021 and reuses them for all three runs.
Omit one flag to test a single network in the blend, or both for the CPU control.
On datasets with multiple splits the CP blends always use local weights.
Inference zeroes all cycles after k, rescales outputs with training-cell EOL statistics
and uses CUDA with TF32 when available. Model training and weights are separate.

### Li-ion v12 results with checkpoints

These are local reruns with the [listed hyperparameters](Selected_hyperparameters.md).
The networks used a single GPU with the two-device batch size, Adam and MSE on
standardized EOL. I selected checkpoints and blend weights by validation MAPE.
The runs used PyTorch 2.11.0+cu128. The repository pins PyTorch 2.4.1.
For CPTransformer I used a batch size of 256, a learning rate of 5e-5 and
a limit of 100 epochs. Early stopping counted five epochs without improvement
after epoch 5. The lowest validation MAPE occurred at epochs 26, 23 and 12
for seeds 42, 2021 and 2024, respectively.

On the same 158 test cells, standalone CPTransformer averaged 0.1763 MAPE
and 0.6056 15%-Acc across the three runs. The Segmented CPU ensemble had
lower MAPE and higher 15%-Acc in all three runs. The paired differences
(CPU minus CPTransformer) were −0.0202 MAPE [−0.0340, −0.0058] and
+5.61 percentage points [+0.55, +10.71] for 15%-Acc.

The following rows use Segmented with weights fitted on seed 2021 validation.
Test scores are three-seed means. I subtracted the CPU control from each
blend, reporting changes in MAPE units and percentage points (pp), respectively.

| Candidates | Validation MAPE (2021) | Test MAPE / 15%-Acc | Δ MAPE [95% CI] | Δ 15%-Acc, pp [95% CI] |
| --- | ---: | --- | --- | --- |
| CPU | 0.22087 | 0.15614 / 0.66177 | — | — |
| CPU + CPMLP | 0.21963 | 0.15478 / 0.67724 | −0.00136 [−0.00466, +0.00212] | +1.55 [+0.12, +3.10] |
| CPU + CPTransformer | 0.21865 | 0.15298 / 0.67652 | −0.00316 [−0.00673, +0.00026] | +1.47 [+0.03, +3.18] |
| CPU + both | 0.21860 | 0.15312 / 0.67863 | −0.00302 [−0.00669, +0.00050] | +1.69 [+0.27, +3.39] |

When both networks were available, validation selected the following weights.

| Observed cycles | Voltage | LogET | WeightedMedianET | CPMLP | CPTransformer |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–10 | 1% | 34% | 39% | 7% | 19% |
| 11–30 | 0% | 34% | 34% | 7% | 25% |
| 31–100 | 0% | 49% | 34% | 0% | 17% |

I estimated marginal 95% confidence intervals from 10,000 paired bootstrap
samples of whole test cells. Each draw kept all 100 prefixes and all three
runs of each sampled cell together. The models and splits remained fixed.
Both networks together improved 15%-Acc over the CPU blend. The MAPE
interval includes zero. These test cells were used in earlier experiments,
so the comparisons are exploratory.

## Tests

```sh
python -m unittest discover -s tests
```
