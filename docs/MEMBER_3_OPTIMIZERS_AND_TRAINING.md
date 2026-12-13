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

Settings defined in `src/config.py` are summarised below:

| Optimiser | Learning Rate | Main Parameters |
|---|---:|---|
| SGD | 0.01 | Momentum = 0.0 |
| SGD with Momentum | 0.01 | Momentum = 0.9 |
| Adam | 0.001 | Betas = (0.9, 0.999), Epsilon = 1e-8 |
| RMSprop | 0.001 | Alpha = 0.99, Epsilon = 1e-8 |
| AdaGrad | 0.01 | Epsilon = 1e-10 |

For all five optimisers, weight decay is set to 0.0.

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

Configured parameters:

- alpha = 0.99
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

Training involves:

1. Loading and checking batches of data.
2. Moving data to the model device.
3. Performing a model forward pass.
4. Computing the loss.
5. Computing gradients.
6. Updating model parameters using an optimiser.
7. Computing training performance statistics.
8. Performing validation after each epoch.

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

**Final full test result: 111 passed in 6.73 seconds, with no failures.**

## 10. Remaining Tasks

The following tasks remain to be completed or checked:

- Final review of the documentation.
- Completion of the AI Tool Use Log.
- Final empirical analysis and comparison of optimisers.
- Comparison of performance, including route quality and training times, between optimisers.
- Any further manual optimiser implementations required by the assessment criteria or team agreement.

The complete project test suite has passed, with 111 successful tests.

Member 4 will complete the final empirical analysis of optimisers, including graphs and comparisons of their performance.

## 11. Summary

Member 3 created a generic optimiser factory. Generic methods were also developed for training and evaluating models, supporting all five optimisers.

Training and validation performance statistics are recorded, together with training execution times. Different optimiser configurations can also be used.

Additional tests were developed to check optimiser creation, training and evaluation functionality, as well as model parameter updates. Testing also covers input validation and the independence of model parameters and optimiser state during evaluation.

The complete project test suite passed, with 111 tests successfully completed.

Theoretical complexity analysis was also carried out to understand the additional computational and storage requirements of each optimiser. Further empirical comparisons are being handled separately.