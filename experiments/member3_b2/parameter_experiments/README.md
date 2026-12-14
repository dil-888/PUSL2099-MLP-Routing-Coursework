
# B2 – Optimizer-Specific Parameter Experiments

## 1. Objective

The objective of this experiment is to investigate how optimizer-specific parameters affect the training performance of the MLP routing model.

This experiment follows the B2 learning-rate sweep. The best learning rate identified for each optimizer was fixed while selected optimizer-specific parameters were varied.

The validation set was used to compare configurations. Selection uses the highest validation accuracy, with lower validation loss breaking ties. The test set was reserved and was not used for parameter selection.

## 2. Experimental Setup

| Setting | Value |
|---|---|
| Dataset | Actual 100-city routing dataset |
| Training samples | 6,930 |
| Validation samples | 1,485 |
| Test samples | 1,485 (reserved) |
| Epochs | 100 |
| Batch size | 32 |
| Random seed | 42 |
| Device | CPU |
| Optimizers | SGD, SGD Momentum, Adam, RMSprop, AdaGrad |
| Configurations | 15 |

### Experimental controls

- The same initial model weights were used for all configurations.
- A fresh optimizer was created for every experiment.
- Training data order was controlled using the same random seed.
- The same training and validation splits were maintained.
- Each optimizer's learning rate was fixed to the best learning rate identified in the B2 learning-rate sweep.
- Only validation performance was used for comparison.
- The test dataset was not evaluated during these experiments.

## 3. Learning Rates Used

| Optimizer | Fixed learning rate |
|---|---:|
| SGD | 0.01 |
| SGD Momentum | 0.01 |
| Adam | 0.0001 |
| RMSprop | 0.0001 |
| AdaGrad | 0.01 |

## 4. Parameter Configurations

Three candidate values were tested for each optimizer.

| Optimizer | Parameter | Tested values |
|---|---|---|
| SGD | weight_decay | 0, 0.0001, 0.001 |
| SGD Momentum | momentum | 0, 0.5, 0.9 |
| Adam | betas | (0.8, 0.999), (0.9, 0.999), (0.95, 0.999) |
| RMSprop | alpha | 0.9, 0.99, 0.999 |
| AdaGrad | initial_accumulator_value | 0, 0.1, 0.5 |

## 5. Experimental Results

The following table presents the validation performance of the best configuration for each optimizer.

| Optimizer | Selected parameter configuration | Selected epoch | Validation accuracy | Validation loss |
|---|---|---:|---:|---:|
| SGD | weight_decay = 0.0 | 98 | 82.29% | 0.583264 |
| SGD Momentum | momentum = 0.9 | 51 | 85.19% | 0.610538 |
| Adam | betas = (0.9, 0.999) | 93 | 87.95% | 0.405181 |
| RMSprop | alpha = 0.9 | 93 | 87.88% | 0.415731 |
| AdaGrad | initial_accumulator_value = 0.0 | 93 | 87.14% | 0.412363 |

### Detailed observations

**SGD**

The default weight decay value of 0.0 achieved the highest validation accuracy. Increasing weight decay to 0.0001 and 0.001 did not improve validation performance.

**SGD Momentum**

A momentum value of 0.9 achieved the highest validation accuracy in this sweep. The configuration with momentum 0.0 produced the same selected-epoch metrics as the SGD baseline.

**Adam**

The beta configuration (0.9, 0.999) achieved the highest validation accuracy under the selection policy. The beta configuration (0.8, 0.999) achieved a slightly lower loss at its selected epoch.

**RMSprop**

The alpha value of 0.9 achieved the highest validation accuracy among the three tested configurations.

**AdaGrad**

The initial accumulator value of 0.0 achieved the highest validation accuracy. Increasing this value to 0.1 and 0.5 reduced validation performance.

## 6. Overall Analysis

Adam with beta values (0.9, 0.999) achieved the highest selected validation accuracy of 87.95%. Its selected-epoch validation loss was 0.405181.

RMSprop and AdaGrad also demonstrated competitive performance. AdaGrad's selected validation accuracy was 87.14%.

The results indicate that optimizer-specific parameter choices can influence model convergence and validation performance.

## 7. Generated Experiment Evidence

The experiment generated the following files:

- `parameter_sweep.py` – experiment implementation.
- `results/parameter_comparison.csv` – comparison of all 15 configurations.
- `results/best_parameters.csv` – best configuration for each optimizer.
- `results/experiment_config.json` – experiment configuration.
- `results/` – individual training history JSON files.
- `logs/parameter_sweep.log` – training execution log.

## 8. Limitations

- The results are based on one controlled experimental run per configuration.
- The comparison is based on validation performance only.
- The test dataset remains reserved for final evaluation.
- The findings apply to the current dataset, model architecture and experimental settings.
- Further repeated-run experiments may be required to assess variability.

## 9. Conclusion

The optimizer-specific parameter experiment successfully evaluated 15 configurations across five optimizers using the actual routing dataset.

Adam with beta values (0.9, 0.999) achieved the highest selected validation accuracy under the documented policy. The result CSV keeps final-epoch metrics separate from selected-best-epoch metrics.

These findings will be used alongside the B2 learning-rate sweep to establish the selected optimizer configurations before final test-set evaluation.
