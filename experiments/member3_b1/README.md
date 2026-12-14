# Member 3 – B1: Optimizer Experiments

## 1. Objective

The objective of this experiment is to compare the initial training behaviour of five optimization algorithms using a controlled synthetic routing-compatible dataset.

The optimizers evaluated are:

- Stochastic Gradient Descent (SGD)
- SGD with Momentum
- Adam
- RMSprop
- AdaGrad

The experiment compares training loss, training accuracy, validation loss, validation accuracy, and execution time.

## 2. Experimental Setup

| Parameter | Configuration |
|---|---|
| Dataset | Synthetic routing-compatible data |
| Number of samples | 320 |
| Input features | 400 |
| Output classes | 100 |
| Batch size | 32 |
| Training epochs | 5 |
| Random seed | 42 |
| Model | MLPModel |
| Initial model weights | Identical for all optimizers |
| Optimizer state | Fresh for each optimizer |

Each sample contains a 400-feature routing state:

- Positions 0-99: Current-city one-hot encoding.
- Positions 100-199: Visited-city mask.
- Positions 200-299: Normalized distances from the current city.
- Positions 300-399: Starting-city one-hot encoding.

The current city and starting city are marked as visited. The target city is selected from the unvisited cities.

All optimizers use the same synthetic dataset, identical initial model parameters, and consistent training conditions.

## 3. Optimizer Configurations

| Optimizer | Learning Rate |
|---|---:|
| SGD | 0.01 |
| SGD Momentum | 0.01 |
| Adam | 0.001 |
| RMSprop | 0.001 |
| AdaGrad | 0.01 |

These are the configured baseline learning rates. A complete learning-rate sweep has not yet been performed.

## 4. Experimental Results

| Optimizer | Final Train Loss | Train Accuracy | Validation Loss | Validation Accuracy |
|---|---:|---:|---:|---:|
| SGD | 3.8902 | 2.19% | 3.8889 | 1.88% |
| SGD Momentum | 3.8566 | 2.50% | 3.8471 | 2.81% |
| Adam | 3.6884 | 5.63% | 3.6227 | 6.88% |
| RMSprop | 3.6954 | 7.50% | 3.6306 | 9.69% |
| AdaGrad | 3.6855 | 7.19% | 3.6100 | 9.38% |

## 5. Observations

### SGD

Standard SGD showed the weakest performance under the selected configuration. Its training and validation losses decreased slowly over the five epochs.

### SGD with Momentum

SGD with Momentum performed better than standard SGD. Momentum improved the rate of loss reduction and produced higher validation accuracy.

### Adam

Adam demonstrated stronger learning behaviour than both SGD configurations. It achieved moderate training and validation accuracy.

### RMSprop

RMSprop achieved the highest validation accuracy in the updated experiment, reaching 9.69%.

### AdaGrad

AdaGrad achieved the lowest validation loss (3.6100), with a validation accuracy of 9.38%.

## 6. Preliminary Conclusion

Based on this synthetic-data experiment, RMSprop achieved the highest validation accuracy, while AdaGrad achieved the lowest validation loss.

The results demonstrate that optimizer selection and learning-rate configuration can significantly affect training behaviour.

However, these findings are preliminary. They do not establish RMSprop as the best optimizer for the actual routing dataset.

## 7. Limitations

- The experiment used synthetic data rather than the complete real-world routing dataset.
- Synthetic target cities were randomly selected from unvisited cities and do not represent an optimized routing policy.
- The same dataset was used for training and validation, so validation results are not an independent measure of generalization performance.
- Only five training epochs were used.
- Only one configured learning rate was tested for each optimizer.
- Alternative optimizer-specific parameter combinations were not compared.
- The experiment does not establish generalization performance on the actual routing problem.
- A repeated-run statistical comparison has not yet been conducted.

## 8. Generated Evidence

The experiment generated the following files in the `results/` directory:

| File | Description |
|---|---|
| `sgd_history.json` | SGD training history |
| `sgd_momentum_history.json` | SGD Momentum training history |
| `adam_history.json` | Adam training history |
| `rmsprop_history.json` | RMSprop training history |
| `adagrad_history.json` | AdaGrad training history |
| `optimizer_comparison.csv` | Combined optimizer comparison |

## 9. Reproducibility

The experiment uses a fixed random seed of 42, identical initial model weights, fresh optimizer instances, and consistent training conditions.

Run the experiment from the repository root using:

```powershell
python -m experiments.member3_b1.optimizer_experiments
```

## 10. Status

**Completed:** Updated controlled synthetic-data comparison of all five optimizers.

**Remaining:** Learning-rate sweeps, optimizer-specific parameter comparisons, and validation using the actual routing dataset.
