# Member 3 – Optimisers and Model Training

## 1. Introduction

Member 3 has completed work relating to optimisers, model training and testing, together with an analysis of computational complexity.

A centralised optimiser factory was used to access the built-in optimisers within PyTorch. This allows for easy replacement of optimiser implementations where necessary.

## 2. Optimiser Factory

**File:** `src/optimizers.py`

The `create_optimizer()` function generates a new optimiser for a given PyTorch model.

Supported optimisers include:

- Stochastic Gradient Descent (SGD)
- SGD with Momentum
- Adam
- RMSprop
- AdaGrad

The factory allows for setting optimiser-specific parameters. It also checks that correct names, learning rates and models are specified, and that appropriate parameter dictionaries are provided where needed.

Copies of parameter dictionaries are made rather than modifying the originals. This helps ensure that shared configurations are not accidentally changed.

## 3. Optimiser Settings

The shared defaults in `src/config.py` are unchanged. The following separate
configuration was selected for the final Category C experiment, based on the
corrected B2 validation results and the team leader's reported approval:

| Optimiser | Shared baseline | B2-selected final settings | Selected B2 validation evidence |
|---|---|---|---|
| SGD | `lr=0.01`, `momentum=0.0`, `weight_decay=0.0` | `lr=0.01`, `momentum=0.0`, `weight_decay=0.0` | Epoch 98; accuracy 0.822896; loss 0.583264 |
| SGD with Momentum | `lr=0.01`, `momentum=0.9`, `weight_decay=0.0` | `lr=0.01`, `momentum=0.9`, `weight_decay=0.0` | Epoch 51; accuracy 0.851852; loss 0.610538 |
| Adam | `lr=0.001`, `betas=(0.9, 0.999)` | `lr=0.0001`, `betas=(0.9, 0.999)` | Epoch 93; accuracy 0.879461; loss 0.405181 |
| RMSprop | `lr=0.001`, `alpha=0.99` | `lr=0.0001`, `alpha=0.9` | LR sweep: epoch 93, accuracy 0.876094, loss 0.408443. Parameter sweep: epoch 93, accuracy 0.878788, loss 0.415731. |
| AdaGrad | `lr=0.01`, `initial_accumulator_value=0.0` | `lr=0.01`, `initial_accumulator_value=0.0` | Epoch 93; accuracy 0.871380; loss 0.412363 |

In both B2 sweeps, a configuration is selected by its highest validation
accuracy; validation loss is used only when accuracy is tied. The listed
maximum accuracies are unique, so the tie-break did not change these choices.
The B2 validation summaries are in
`experiments/member3_b2/real_data/results/best_learning_rates.csv` and
`experiments/member3_b2/parameter_experiments/results/best_parameters.csv`.
The experiment configuration files record that test data was not used.

Parameters not varied by B2 retain the values from
`src/optimizers.py`: SGD uses `dampening=0.0` and `nesterov=False`; SGD with
Momentum uses the same values; Adam uses `eps=1e-8` and `weight_decay=0.0`;
RMSprop uses `eps=1e-8`, `momentum=0.0`, `centered=False`, and
`weight_decay=0.0`; AdaGrad uses `eps=1e-10`, `lr_decay=0.0`, and
`weight_decay=0.0`. These retained values were not independently selected by
the B2 sweeps.

The team leader authorized completion after reviewing the Member 3 work, as
reported by Member 3. The final experiment configuration is recorded in
`experiments/member3_final/final_experiment_config.json`; the prior provisional
run remains preserved in `results/member3_provisional_final/`. No shared
defaults were changed.

## 4. Update Formulae

Let:

- theta_t = model parameters at time t
- g_t = gradient of the loss
- eta = learning rate
- epsilon = small value for numerical stability
- mu = momentum factor

### 4.1 Stochastic Gradient Descent (SGD)

Model parameters are updated using the gradient of the loss to guide the update.

`theta_(t+1) = theta_t - eta * g_t`

The optimiser adjusts parameters in the opposite direction to the gradient.

### 4.2 SGD with Momentum

Momentum is used to further assist in optimisation by considering previous gradients.

`v_t = mu * v_(t-1) + g_t`

`theta_(t+1) = theta_t - eta * v_t`

Configured momentum:

`mu = 0.9`

### 4.3 Adam

Adam uses both momentum and adaptive learning rates. First and second moments of the gradients are calculated.

First moment:

`m_t = beta1 * m_(t-1) + (1 - beta1) * g_t`

Second moment:

`v_t = beta2 * v_(t-1) + (1 - beta2) * g_t^2`

Bias correction:

`m_hat = m_t / (1 - beta1^t)`

`v_hat = v_t / (1 - beta2^t)`

Parameter update:

`theta_(t+1) = theta_t - eta * m_hat / (sqrt(v_hat) + epsilon)`

Configured parameters:

- beta1 = 0.9
- beta2 = 0.999
- epsilon = 1e-8

### 4.4 RMSprop

RMSprop stores a running average of squared gradients.

`s_t = alpha * s_(t-1) + (1 - alpha) * g_t^2`

Parameter update:

`theta_(t+1) = theta_t - eta * g_t / (sqrt(s_t) + epsilon)`

Selected final parameters:

- alpha = 0.9
- epsilon = 1e-8
- momentum = 0.0
- centered = False

### 4.5 AdaGrad

AdaGrad keeps a running sum of the squares of the gradients.

`G_t = G_(t-1) + g_t^2`

Parameter update:

`theta_(t+1) = theta_t - eta * g_t / (sqrt(G_t) + epsilon)`

Configured epsilon:

`epsilon = 1e-10`

## 5. Computational Complexity

Let P denote the number of model parameters that can be trained.

For each optimiser, during each optimisation step, the optimiser accesses both model gradients and model parameters.

The following table shows the theoretical additional computational cost associated with each optimiser, excluding costs related to model forward and backward passes.

| Optimiser | Update Cost | Extra Optimiser Data |
|---|---|---|
| SGD | O(P) | O(1) |
| SGD with Momentum | O(P) | O(P) |
| Adam | O(P) | O(P) |
| RMSprop | O(P) | O(P) |
| AdaGrad | O(P) | O(P) |

### 5.1 Computational Cost

All five optimisers have parameter update costs of O(P) per optimisation step.

Each optimiser processes model parameters and their corresponding gradients. However, the amount of additional data stored depends on the optimiser.

Standard SGD does not require additional per-parameter optimiser state. SGD with Momentum, Adam, RMSprop and AdaGrad maintain additional values during training.

### 5.2 Computational Storage

No additional per-parameter optimiser data is required for standard SGD.

For SGD with Momentum, a momentum value is stored for each model parameter.

For Adam, both first and second moment estimates are stored.

For RMSprop, a running average of squared gradients is stored.

For AdaGrad, a running sum of squared gradients is stored.

These details relate only to additional optimiser data. Model parameters, gradients, temporary data structures and system overhead are not included.

Note that for both RMSprop and standard SGD, momentum is not used in the current configuration.

## 6. Training

**Files:** `src/trainer.py` and `src/config.py`

Project settings are as follows:

| Setting | Value |
|---|---:|
| Input size | 400 |
| Hidden sizes | 128, 64 |
| Output size | 100 |
| Epochs | 100 |
| Batch size | 32 |
| Random seed | 42 |
| Device | CPU |
| Loss | Cross Entropy |

The training method enables training in batches. It also moves both inputs and targets to the device used for model processing.

The mask identifying visited cities is obtained from:

`features[:, 100:200]`

For the final comparison, `src/main.py` creates the 70/15/15 route
splits once using seed 42 and passes the resulting train, validation, and test
datasets to the benchmark. `src/benchmark.py` starts each optimizer from the
same cloned initial model state, resets Python, NumPy, and PyTorch seeds, and
creates fresh DataLoaders with the same training-order seed. Every optimizer
uses the same architecture, masked Cross-Entropy loss, batch size, epoch
count, CPU device, and evaluation method. Validation runs at the end of each
epoch. Test classification and route evaluation occur after the fixed 100th
epoch; the final-epoch model is evaluated without selecting a checkpoint by
test results.

Training involves:

1. Loading and checking batches of data.
2. Moving data to the model device.
3. Performing a model forward pass.
4. Computing the loss.
5. Computing gradients.
6. Updating model parameters using an optimiser.
7. Computing training performance statistics.
8. Performing validation after each epoch.

### Optimizer Updates Per Epoch

The training loop performs one optimizer update for every batch because `optimizer.step()` is called once per training batch.

The actual training configuration uses 6,930 training samples and a batch size of 32. Since `drop_last` is not explicitly enabled, the final incomplete batch is included.

Updates per epoch:

\[
\left\lceil \frac{6930}{32} \right\rceil = 217
\]

This consists of 216 full batches and one final batch containing 18 samples.

For 100 epochs:

\[
217 \times 100 = 21,700
\]

Therefore, the model performs 217 optimizer updates per epoch and 21,700 updates over the complete 100-epoch training process.

### Training-Loop Complexity Analysis

The training loop processes the complete training dataset in batches during each epoch. The number of batches per epoch is calculated as:

\[
\left\lceil \frac{N}{B} \right\rceil
\]

where N is the number of training samples and B is the batch size.

For this project:

- Training samples (N): 6,930
- Batch size (B): 32
- Epochs (E): 100
- Model architecture: 400 → 128 → 64 → 100
- Total trainable parameters (P): 66,084

Let the layer widths be `d0, d1, ..., dL`. For a dense MLP, the multiply-add
work for one forward pass is proportional to:

\[
W = \sum_{l=0}^{L-1} d_l d_{l+1}
\]

Backpropagation has the same asymptotic order as the forward pass. Let `P` be
the number of trainable weights and biases. An optimizer update over the
parameters costs `O(P)` per batch. The model dimensions are `400 → 128 → 64 →
100`, giving `W = 65,792` weights and `P = 66,084` trainable parameters.

For `N_train` training samples, batch size `B`, and `E` epochs, the training
cost is:

\[
O(E \times N_{train} \times W + E \times \lceil N_{train}/B \rceil \times P)
\]

Validation runs once per epoch, and final test classification evaluation
runs once after training. With `N_val` and `N_test` samples, the training and
classification evaluation cost is:

\[
O(E(N_{train}+N_{val})W + E\lceil N_{train}/B\rceil P + N_{test}W)
\]

For this experiment, `N_train=6,930`, `N_val=N_test=1,485`, `B=32`, and
`E=100`. There are `ceil(6,930/32)=217` training batches per epoch, including
the final partial batch, for 21,700 optimizer updates per optimizer. The
formula accounts for dataset size, batch size, epoch count, and model width.
Sequential route prediction and route metric calculation are a separate
evaluation workload and are not included in this training-loop bound.

The optimizer-state memory is `O(1)` extra state for standard SGD (no momentum
buffers) and `O(P)` for the other four optimizers.
This theoretical analysis does not predict measured runtime, which also
depends on hardware, memory traffic, batching, libraries, and implementation
overhead.

## 7. Generic Model Evaluation

A generic method, `evaluate_model()`, can be used to evaluate models.

During evaluation:

- The model is set to evaluation mode.
- `torch.no_grad()` is used to prevent gradient calculations.
- Loss and classification accuracy are computed.
- Masked model outputs are used.
- A weighted average loss, based on the number of samples, is calculated.
- Finally, the original model mode is restored.

This method can be used with a provided evaluation DataLoader, including a final test DataLoader.

For each sample, visited-city logits are set to negative infinity before the
softmax loss and before taking the predicted class. If `z_i` is the masked
logit vector and `y_i` is the next-city target, the batch loss is mean
Cross-Entropy:

\[
L = -\frac{1}{B}\sum_{i=1}^{B}\log\left(\operatorname{softmax}(z_i)_{y_i}\right)
\]

Targets must be unvisited cities. Accuracy is the proportion of examples for
which the highest-scoring unvisited city equals the target:

\[
\operatorname{accuracy} = \frac{1}{N}\sum_{i=1}^{N}
\mathbf{1}[\arg\max_j z_{i,j}=y_i]
\]

Evaluation combines batch mean losses using each batch's sample count, then
divides by the total number of examples. This makes the reported loss
sample-weighted, including a smaller final batch.

## 8. Training Logging

The training method returns a dictionary containing the following information:

| Metric | Description |
|---|---|
| train_loss | Average training loss per epoch |
| train_accuracy | Training classification accuracy |
| val_loss | Average validation loss |
| val_accuracy | Validation classification accuracy |
| epoch_time | Training time in seconds |

Training time is measured using the `time.perf_counter()` function.

Validation time is not included in `epoch_time`, since the timer is stopped before validation begins.

One entry is added to each of the lists within the returned dictionary for every completed training epoch.

## 9. Independent Testing

**File:** `tests/test_optimizers_trainer.py`

Various aspects have been tested, including:

- Creation of each of the five optimisers.
- Handling of incorrect optimiser names.
- Training.
- Evaluation.
- Mock differentiable loss dependencies.
- Separately mocked models and synthetic data.
- Independent training using each of the five optimisers.
- Model parameter updates.
- Weighted average loss during evaluation.
- Recording of performance statistics.
- Detection of non-finite losses.
- Incorrect input feature and target data shapes.
- Incorrect input feature and target data types.
- Preservation of model parameters during evaluation.
- Preservation of optimiser state during evaluation.
- Restoration of model training mode after evaluation.
- Exclusion of validation time from training epoch times.

### 9.1 Successful Independent Tests

The following individual tests were successfully completed during development:

| Test Area | Successful Tests |
|---|---:|
| Initial optimiser and trainer tests | 10 |
| Non-finite loss | 1 |
| Incorrect feature shape | 1 |
| Incorrect target shape | 1 |
| Incorrect feature data type | 1 |
| Incorrect target data type | 1 |
| Separately mocked components | 1 |
| Five independent optimiser tests | 5 |
| Model parameter updates | 1 |
| Weighted average evaluation loss | 1 |
| Performance logging | 1 |
| Excluding validation time | 1 |
| Preserving evaluation model parameters | 1 |
| Preserving evaluation optimiser state | 1 |

After these individual tests, the complete project test suite was executed.

The latest full project suite passed **129 tests**. The cross-member tests in
`tests/test_member_integration.py` passed **9 tests**, covering the actual
generated routing data, Member 2 model/loss/masking, all five optimizers,
Member 4's benchmark, and the reduced pipeline smoke run. The selection-policy
tests are in `tests/test_member3_b2_selection.py`. Saved final outputs are
validated by `tests/test_member_final_experiment_outputs.py`.

## 10. Remaining Approvals and Limitations

The implementation and final experiment are complete in this branch. The
team leader's authorization was reported by Member 3. The final experiment
uses one seed, so it does not estimate run-to-run variation or establish
statistical significance.

The saved baseline run in `results/` used the prior configured defaults.
Training-time comparisons between that run and the final run are not
controlled because their recorded Python versions and CPU models differ.
Within-run optimizer comparisons share the same hardware, software versions,
data splits, seed, initial weights, batch order, model, loss, epoch count, and
evaluation procedure.

The test split is evaluated after each fixed 100-epoch training run and is not
used to select or revise configurations. The final-epoch model is evaluated,
as specified in the Shared Interface Agreement.

## 11. Summary

Member 3 provides a generic optimizer factory and shared training and
evaluation functions for all five optimizers. Cross-member tests exercise the
actual current interfaces and the full test suite passes. The B2-selected
configurations have been run as the final Category C experiment after team
leader authorization was reported by Member 3.

## 12. Final Category C Experiment Results

The run used the B2-selected configuration for 100 epochs, batch size 32,
seed 42, CPU, and the common 70/15/15 data split. All five optimizer runs
completed successfully. The complete per-epoch history, configuration, route
evaluation, and plots are saved under `results/member3_final/`. The earlier
provisional results remain preserved under `results/member3_provisional_final/`.

The table reports final-epoch test metrics and route evaluation. Test metrics
are reported for evaluation only; they were not used to revise the selected
configurations.

| Optimiser | Final-epoch test accuracy | Final-epoch test loss | Route validity | Mean route distance | Mean relative gap |
|---|---:|---:|---:|---:|---:|
| SGD | 0.819529 | 0.571810 | 1.000 | 941.329 | 10.706% |
| SGD with Momentum | 0.848485 | 0.817523 | 1.000 | 876.277 | 3.070% |
| Adam | 0.865993 | 0.417677 | 1.000 | 907.881 | 6.767% |
| RMSprop | 0.868013 | 0.417678 | 1.000 | 913.579 | 7.415% |
| AdaGrad | 0.865993 | 0.409247 | 1.000 | 899.449 | 5.804% |

For context, the saved baseline in `results/` used the previous optimizer
defaults. The following test-set comparison is descriptive and did not affect
the selected configurations:

| Optimiser | Baseline test accuracy | Final test accuracy | Baseline test loss | Final test loss |
|---|---:|---:|---:|---:|
| SGD | 0.819529 | 0.819529 | 0.571613 | 0.571810 |
| SGD with Momentum | 0.852525 | 0.848485 | 0.816222 | 0.817523 |
| Adam | 0.855892 | 0.865993 | 0.895019 | 0.417677 |
| RMSprop | 0.849158 | 0.868013 | 0.887900 | 0.417678 |
| AdaGrad | 0.865993 | 0.865993 | 0.409218 | 0.409247 |

The existing baseline and the final run record the same dataset path,
split ratios, seed, and split counts, but the saved baseline does not contain
split membership identifiers or hashes for a direct row-by-row comparison.
The test figures should therefore be interpreted as a descriptive rerun,
not as an independently replicated estimate. The run metadata also records
different Python versions and CPU models, so training-time comparisons
between runs are not controlled.

The final output contains 500 epoch-history rows (100 for each optimizer),
five successful benchmark summary rows, and 75 route-evaluation rows. The
final output matches the earlier provisional run on final test and route
metrics; the earlier files were not overwritten. Run the final experiment
with `experiments/member3_final/run_final_experiment.py`. Its configuration
and runner preserve the shared defaults and refuse to overwrite existing
final results.
