# Member 3 – B2: Learning Rate Experiments

## 1. Objective

The objective of B2 was to investigate how different learning rates affect the training behaviour of five optimization algorithms.

Two experiments were conducted:

1. An initial controlled experiment using synthetic routing-compatible data.
2. A follow-up experiment using the actual 100-city routing dataset.

Three learning rates were evaluated:

- 0.0001
- 0.001
- 0.01

A total of 15 configurations were tested in each experiment.

## 2. Optimizers Tested

1. SGD
2. SGD with Momentum
3. Adam
4. RMSprop
5. AdaGrad

Each optimizer was tested using all three learning rates.

---

## 3. Experiment A – Synthetic Data

### 3.1 Experimental Setup

| Parameter | Configuration |
|---|---|
| Dataset | Synthetic routing-compatible dataset |
| Samples | 320 |
| Input features | 400 |
| Output classes | 100 |
| Batch size | 32 |
| Epochs | 5 |
| Random seed | 42 |
| Training samples | 256 |
| Validation samples | 64 |
| Configurations | 15 |

All configurations used identical initial model weights, the same dataset split and consistent training conditions.

### 3.2 Results

| Optimizer | Learning Rate | Final Validation Loss | Final Validation Accuracy |
|---|---:|---:|---:|---:|
| SGD | 0.0001 | 3.9194 | 0.00% |
| SGD | 0.001 | 3.9192 | 0.00% |
| SGD | 0.01 | 3.9181 | 0.00% |
| SGD Momentum | 0.0001 | 3.9193 | 0.00% |
| SGD Momentum | 0.001 | 3.9184 | 0.00% |
| SGD Momentum | 0.01 | 3.9155 | 1.56% |
| Adam | 0.0001 | 3.9166 | 0.00% |
| Adam | 0.001 | 4.0009 | 3.12% |
| Adam | 0.01 | 6.7839 | 1.56% |
| RMSprop | 0.0001 | 3.9180 | 0.00% |
| RMSprop | 0.001 | 4.4438 | 0.00% |
| RMSprop | 0.01 | 4.5377 | 0.00% |
| AdaGrad | 0.0001 | 3.9185 | 0.00% |
| AdaGrad | 0.001 | 3.9176 | 0.00% |
| AdaGrad | 0.01 | 4.4010 | 0.00% |

These are final-epoch metrics. Hyperparameter selection uses each saved history's highest validation accuracy, with lower validation loss breaking ties.

### 3.3 Selected Learning Rate per Optimizer

| Optimizer | Selected Learning Rate | Selected Epoch | Validation Accuracy | Validation Loss |
|---|---:|---:|---:|---:|
| SGD | 0.01 | 5 | 0.00% | 3.918072 |
| SGD Momentum | 0.01 | 4 | 1.56% | 3.915293 |
| Adam | 0.01 | 1 | 3.13% | 3.913534 |
| RMSprop | 0.01 | 1 | 3.13% | 3.910594 |
| AdaGrad | 0.01 | 1 | 3.13% | 3.894646 |

These results were preliminary because the dataset used random synthetic features and targets.

---

## 4. Experiment B – Actual Routing Dataset

### 4.1 Objective

The second experiment repeated the learning-rate comparison using the actual 100-city TSP distance matrix.

The experiment used the existing project routing pipeline, including:

- Distance matrix loading and validation.
- Distance normalization.
- Nearest-neighbour and 2-opt reference route generation.
- Route splitting.
- Training-data generation.
- Existing MLP model, optimizer factory and training functions.
- Existing visited-city masking and cross-entropy loss.

### 4.2 Experimental Setup

| Parameter | Configuration |
|---|---|
| Dataset | 100-city TSP distance matrix |
| Input features | 400 |
| Output classes | 100 |
| Model architecture | 400 → 128 → 64 → 100 |
| Optimizers | 5 |
| Learning rates | 0.0001, 0.001, 0.01 |
| Total configurations | 15 |
| Epochs | 100 |
| Batch size | 32 |
| Random seed | 42 |
| Device | CPU |
| Training samples | 6,930 |
| Validation samples | 1,485 |
| Test samples | 1,485 (reserved) |

All configurations used:

- Identical initial model weights.
- Fresh optimizer instances.
- The same training-data split.
- The same seeded training-data order.
- The same model architecture and training conditions.

The test split was not evaluated or used for learning-rate selection.

### 4.3 Complete Results

| Optimizer | Learning Rate | Selected Epoch | Validation Accuracy | Validation Loss |
|---|---:|---:|---:|---:|
| SGD | 0.0001 | 100 | 5.72% | 3.626576 |
| SGD | 0.001 | 100 | 19.60% | 3.095946 |
| SGD | 0.01 | 98 | 82.29% | 0.583264 |
| SGD Momentum | 0.0001 | 100 | 19.33% | 3.099436 |
| SGD Momentum | 0.001 | 98 | 82.42% | 0.566479 |
| SGD Momentum | 0.01 | 51 | 85.19% | 0.610538 |
| Adam | 0.0001 | 93 | 87.95% | 0.405181 |
| Adam | 0.001 | 81 | 86.87% | 0.820838 |
| Adam | 0.01 | 23 | 84.44% | 0.702201 |
| RMSprop | 0.0001 | 93 | 87.61% | 0.408443 |
| RMSprop | 0.001 | 69 | 87.54% | 0.603076 |
| RMSprop | 0.01 | 25 | 11.18% | 3.599017 |
| AdaGrad | 0.0001 | 100 | 14.28% | 3.497391 |
| AdaGrad | 0.001 | 100 | 71.18% | 1.336880 |
| AdaGrad | 0.01 | 93 | 87.14% | 0.412363 |

### 4.4 Best Learning Rate per Optimizer

The following configurations achieved the highest validation accuracy for each optimizer. Lower validation loss breaks ties.

| Optimizer | Selected Learning Rate | Selected Epoch | Validation Accuracy | Validation Loss |
|---|---:|---:|---:|---:|
| SGD | 0.01 | 98 | 82.29% | 0.583264 |
| SGD Momentum | 0.01 | 51 | 85.19% | 0.610538 |
| Adam | 0.0001 | 93 | 87.95% | 0.405181 |
| RMSprop | 0.0001 | 93 | 87.61% | 0.408443 |
| AdaGrad | 0.01 | 93 | 87.14% | 0.412363 |

### 4.5 Observations

**SGD**

The learning rate of 0.01 achieved the highest validation accuracy among the three tested configurations.

**SGD with Momentum**

The learning rate of 0.01 achieved the best validation result for this optimizer.

**Adam**

The learning rate of 0.0001 achieved the highest validation accuracy for this optimizer.

**RMSprop**

The learning rate of 0.0001 achieved the highest validation accuracy for this optimizer.

**AdaGrad**

The learning rate of 0.01 produced the strongest validation result among the tested configurations.

### 4.6 Overall Findings

Adam with a learning rate of 0.0001 achieved the highest selected validation accuracy (87.95%) among the tested learning-rate configurations.

Selected-best-epoch metrics are reported separately from final-epoch metrics in `real_data/results/learning_rate_comparison.csv`.

The results demonstrate that learning-rate selection affects the training behaviour of different optimizers. A single learning rate does not necessarily produce the best result for every optimizer.

These findings apply to the tested dataset, architecture, random seed and training configuration. They do not establish globally optimal learning rates.

---

## 5. Limitations

- Only three learning-rate candidates were tested.
- No repeated-run statistical analysis was conducted.
- Results are based on a single random seed.
- The synthetic experiment used random features and targets.
- The real-data experiment used the existing reference-route generation method.
- The test split was reserved and has not been evaluated in this learning-rate selection experiment.
- Further testing is required to assess generalization and route quality.

---

## 6. Generated Files

### Synthetic experiment

Location: `experiments/member3_b2/results/`

- Individual JSON training histories for all 15 configurations.
- `learning_rate_comparison.csv`.
- `best_learning_rates.csv`, selected by validation accuracy and then loss.

### Real-data experiment

Location: `experiments/member3_b2/real_data/results/`

- Individual JSON training histories for all 15 configurations.
- `learning_rate_comparison.csv`.
- `best_learning_rates.csv`.
- `experiment_config.json`.

Training log:

`experiments/member3_b2/real_data/logs/learning_rate_sweep.log`

---

## 7. Reproducibility

Run the synthetic experiment from the repository root:

```powershell
python .\experiments\member3_b2\learning_rate_sweep.py
```

Run the real-data experiment:

```powershell
python .\experiments\member3_b2\real_data\learning_rate_sweep.py
```

Both experiments use a fixed random seed of 42.

---

## 8. Status

**Synthetic experiment:** Completed.

**Real-data learning-rate sweep:** Completed (15 successful configurations, 0 failures).

**Learning-rate comparison:** Completed using validation results.

**Final test evaluation:** Not yet performed.

**Further work:** Evaluate the selected configurations on the reserved test split and investigate repeated-run performance.

---

## 10. Optimizer-Specific Parameter Experiments

Following the learning-rate sweep, an additional experiment was conducted using the actual routing dataset to investigate optimizer-specific parameter settings.

A total of 15 configurations were evaluated across five optimizers, using three parameter candidates for each optimizer.

### Best validation results

| Optimizer | Selected parameter | Selected epoch | Validation accuracy | Validation loss |
|---|---|---:|---:|---:|---:|
| SGD | weight_decay = 0.0 | 98 | 82.29% | 0.583264 |
| SGD Momentum | momentum = 0.9 | 51 | 85.19% | 0.610538 |
| Adam | betas = (0.9, 0.999) | 93 | 87.95% | 0.405181 |
| RMSprop | alpha = 0.9 | 93 | 87.88% | 0.415731 |
| AdaGrad | initial_accumulator_value = 0.0 | 93 | 87.14% | 0.412363 |

The selected configuration for each optimizer uses highest validation accuracy, with lower validation loss breaking ties. Selected-best-epoch metrics remain separate from final-epoch metrics in the result CSV files.

The experiment used the same initial model weights, training and validation splits, and controlled training order. The test dataset remained unused.

### Experiment documentation and evidence

Detailed methodology, all tested parameter values, observations, limitations and results are documented in:

`parameter_experiments/README.md`

Generated evidence is available in:

- `parameter_experiments/results/`
- `parameter_experiments/logs/`

### Status

The learning-rate sweep and optimizer-specific parameter experiments have been completed successfully. Final test-set evaluation and remaining validation checks are still pending.
