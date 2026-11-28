# Shared Interface Agreement

## PUSL2099 — Algorithms for Machine Learning

**Project:** Intelligent Routing and Decision System  
**Repository:** PUSL2099-MLP-Routing-Coursework  
**Document Version:** 0.2

**Document Status:** PROVISIONAL — Pending Team Approval and Lecturer Clarification
**Document Owner:** Member 1  
**Applicable Members:** All four project members

**Related Documents:**

- [Lecture-Based Technical Review](LECTURE_BASED_TECHNICAL_REVIEW.md)
- [Revised Development Plan](REVISED_DEVELOPMENT_PLAN.md)

---



## 1. Purpose

This document establishes the shared technical agreement for developing, testing and integrating the Intelligent Routing and Decision System.

Its objectives are to:

- Enable independent development by all four team members.
- Establish consistent data formats and function interfaces.
- Minimize integration errors and merge conflicts.
- Ensure fair comparisons between optimization algorithms.
- Support reproducible experiments.
- Establish common testing and acceptance requirements.
- Provide a central technical reference for the project.
- Enable agreed low-risk implementation while awaiting lecturer clarification.
- Maintain unresolved technical decisions as provisional.

All members should follow the agreed contracts. Changes affecting another member must be communicated and approved before implementation.

### 1.1 Relationship with Supporting Documents

This agreement must be read together with:

- [Lecture-Based Technical Review](LECTURE_BASED_TECHNICAL_REVIEW.md)
- [Revised Development Plan](REVISED_DEVELOPMENT_PLAN.md)

The Lecture-Based Technical Review provides theoretical justification for the proposed technical approach and identifies unresolved technical decisions.

The Revised Development Plan defines implementation categories, development phases, authorization requirements and team coordination procedures.

The Shared Interface Agreement defines the technical contracts that members must follow during authorized development.

Any inconsistency between these documents must be resolved through team review before the affected implementation begins.

### 1.2 Development Authorization

Following team agreement and establishment of the reviewed documentation baseline, selected low-risk implementation activities may begin without waiting for lecturer clarification.

Experimental implementation must remain provisional, modular and replaceable.

Deferred implementation and final experiments must not begin until the relevant technical decisions, dependencies and authorization requirements have been addressed.

This document describes a proposed technical design. It does not replace the official coursework assessment brief or constitute formal lecturer approval.

---


## 2. Project Overview

The proposed system uses a Multi-Layer Perceptron (MLP) to support routing decisions for a Travelling Salesperson Problem involving 100 cities.

The system aims to construct a valid, low-cost route that visits every city exactly once before returning to the starting city.

The proposed approach consists of:

1. Loading and validating the supplied distance matrix.
2. Generating reference routes using Nearest Neighbor and 2-opt.
3. Converting reference routes into classification training samples.
4. Training an MLP to predict the next unvisited city.
5. Comparing five optimization algorithms under controlled experimental conditions.
6. Generating complete routes using the trained models.
7. Evaluating classification performance, execution time and route quality.
8. Producing comparative results, graphs and analytical documentation.

The reference routes are heuristic solutions and are not guaranteed to be globally optimal.

---

## 3. Team Responsibilities

| Member | Assigned Branch | Primary Responsibility |
|---|---|---|
| Member 1 | feature/data-routing | Data preprocessing and routing |
| Member 2 — Tharani | feature/mlp-model | MLP architecture and loss function |
| Member 3 — Jayen | feature/optimizers | Optimizers and model training |
| Member 4 — Nadun | feature/benchmarking | Benchmarking, evaluation and visualization |

### 3.1 Member 1 — Data Preprocessing and Routing

Assigned files:

- `src/data_loader.py`
- `src/preprocessing.py`
- `src/routing.py`
- `src/route_utils.py`

Responsibilities:

- Load and validate the distance matrix.
- Normalize distance values.
- Encode routing states.
- Generate heuristic reference routes.
- Prepare training, validation and testing datasets.
- Prevent equivalent-route leakage between dataset splits.
- Implement MLP-based route generation.
- Validate complete routes.
- Calculate route distances and reference-route gaps.
- Test all assigned components.
- Document algorithm selection and computational complexity.

### 3.2 Member 2 — MLP Architecture and Loss Function

Assigned files:

- `src/mlp_model.py`
- `src/loss.py`

Responsibilities:

- Design and implement the MLP architecture.
- Implement forward propagation.
- Implement visited-city masking.
- Implement masked Cross-Entropy loss.
- Provide a prediction adapter for route generation.
- Verify gradient calculation.
- Test model inputs, outputs and loss functions.
- Document model architecture and forward/backward propagation complexity.

### 3.3 Member 3 — Optimizers and Model Training

Assigned files:

- `src/optimizers.py`
- `src/trainer.py`

Responsibilities:

- Implement or configure the five required optimizers.
- Implement the training loop.
- Implement validation and evaluation functions.
- Record training loss and classification accuracy.
- Measure training execution time per epoch.
- Ensure consistent masking during training and evaluation.
- Test optimizer and training behaviour.
- Document optimizer update rules and computational complexity.

### 3.4 Member 4 — Benchmarking, Evaluation and Visualization

Assigned files:

- `src/benchmark.py`
- `src/visualization.py`
- `src/main.py`

Responsibilities:

- Coordinate the complete experimental pipeline.
- Convert NumPy datasets into PyTorch DataLoaders.
- Control experimental conditions.
- Compare all five optimizers.
- Perform final classification and route evaluation.
- Generate CSV result files.
- Generate comparative graphs.
- Record the actual experimental configuration.
- Relate empirical results to theoretical complexity.
- Test the benchmarking and visualization pipeline.

---

## 4. Proposed Repository Structure

```text
PUSL2099-MLP-Routing-Coursework/
│
├── data/
│   └── tsp_data_100_distance_matrix.csv
│
├── docs/
│   ├── SHARED_INTERFACE_AGREEMENT.md
│   ├── LECTURE_BASED_TECHNICAL_REVIEW.md
│   └── REVISED_DEVELOPMENT_PLAN.md
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── routing.py
│   ├── route_utils.py
│   ├── mlp_model.py
│   ├── loss.py
│   ├── optimizers.py
│   ├── trainer.py
│   ├── benchmark.py
│   ├── visualization.py
│   └── main.py
│
├── tests/
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_routing.py
│   ├── test_route_utils.py
│   ├── test_mlp_model.py
│   ├── test_loss.py
│   ├── test_optimizers.py
│   ├── test_trainer.py
│   ├── test_benchmark.py
│   ├── test_visualization.py
│   ├── test_interfaces.py
│   ├── test_integration.py
│   └── test_end_to_end.py
│
├── results/
│   ├── training_history.csv
│   ├── benchmark_summary.csv
│   ├── route_evaluation.csv
│   ├── experiment_config.json
│   └── figures/
│       ├── accuracy_comparison.png
│       ├── loss_comparison.png
│       ├── execution_time_comparison.png
│       ├── test_accuracy_comparison.png
│       ├── route_distance_comparison.png
│       └── route_validity_comparison.png
│
├── report/
├── .gitignore
├── requirements.txt
└── README.md
```


This structure represents the proposed completed repository.
Not all implementation, testing and result files currently exist.

The documentation directory contains:

- `SHARED_INTERFACE_AGREEMENT.md` — Shared technical contracts.
- `LECTURE_BASED_TECHNICAL_REVIEW.md` — Theoretical justification and provisional technical decisions.
- `REVISED_DEVELOPMENT_PLAN.md` — Implementation categories, development phases and authorization requirements.

The documentation baseline must be reviewed and agreed upon by the team before authorized implementation begins.


---

## 5. Shared Data Contract

### 5.1 Original Distance Matrix

Dataset location:

```text
data/tsp_data_100_distance_matrix.csv
```

Previously verified dataset properties:

| Property | Value |
|---|---|
| Number of cities | 100 |
| Matrix shape | (100, 100) |
| Numerical values | 10,000 |
| Data type | NumPy float64 |
| Minimum value | 0.0 |
| Minimum off-diagonal distance | 0.63 |
| Maximum value | 126.8 |
| Mean off-diagonal distance | Approximately 53.5976 |
| Missing values | 0 |
| Infinite values | 0 |
| Negative values | 0 |
| Matching row and column labels | True |
| Zero diagonal | True |
| Symmetric matrix | True |

The matrix must be interpreted as follows:

- `matrix[i, j]` represents the distance between city `i` and city `j`.
- City indices range from 0 to 99.
- City labels follow the `City_0` to `City_99` convention.
- Row and column labels must be checked for correct ordering.
- CSV labels must not be included in the numerical matrix.
- The original CSV must remain unchanged.
- Distance units must not be assumed to represent kilometres or another physical unit without confirmation.

### 5.2 Normalized Distance Matrix

The proposed normalization method is maximum-value normalization.

```text
normalized_distance = original_distance / maximum_distance
```

| Property | Contract |
|---|---|
| Variable | normalized_matrix |
| Shape | (100, 100) |
| Data type | np.float32 |
| Value range | 0 to 1 |

The maximum distance must be calculated from the supplied matrix rather than hard-coded.

The normalized matrix is used for model input features.

The original matrix is used for route distance calculations.

### 5.3 Routing State Representation

Each classification sample contains exactly 400 features.

| Feature Group | Python Slice | Length | Encoding |
|---|---|---:|---|
| Current city | 0:100 | 100 | One-hot |
| Visited cities | 100:200 | 100 | Binary mask |
| Distances from current city | 200:300 | 100 | Normalized distances |
| Starting city | 300:400 | 100 | One-hot |

Feature ordering must remain identical across all components.

Each feature vector must have:

```text
Shape: (400,)
Data type: np.float32
```

Validation rules:

- Current-city and starting-city vectors must each contain exactly one active index.
- The visited-city mask must contain only zero and one.
- Current and starting cities must be marked as visited.
- Distance features must match the normalized distance row for the current city.
- All feature values must be finite.

### 5.4 Classification Labels

Each target label represents the next unvisited city in the reference route.

```text
Data type: np.int64
Valid range: 0–99
```

Rules:

- Labels must be integer city indices.
- Labels must not be one-hot encoded.
- The target city must not already be visited.
- The final return to the starting city is handled by routing logic.
- A complete 100-city reference route generates 99 classification samples.
- No classification sample may contain an all-visited state.

### 5.5 Complete Route Representation

A complete route must:

- Contain 101 integer city indices.
- Start and finish at the same city.
- Visit each of the 100 cities exactly once before returning.
- Contain no invalid city indices.

Example for a smaller illustrative problem:

```text
[0, 2, 4, 1, 3, 0]
```

### 5.6 Dataset Splitting

Proposed target ratios:

| Dataset | Ratio |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

Reference routes must be split before generating classification samples.

Equivalent tours, including rotations and reversals, must remain within the same dataset split.

The actual ratios may differ depending on the number and sizes of distinct route groups.

If there are insufficient distinct groups to create valid non-empty splits, dataset preparation must stop and the strategy must be reviewed.

The test dataset must not be used for hyperparameter selection.

### 5.7 Dataset Shapes

| Variable | Shape | Data Type |
|---|---|---|
| X_train | (N_train, 400) | np.float32 |
| y_train | (N_train,) | np.int64 |
| X_val | (N_val, 400) | np.float32 |
| y_val | (N_val,) | np.int64 |
| X_test | (N_test, 400) | np.float32 |
| y_test | (N_test,) | np.int64 |

Here, N represents the number of classification samples, not the number of cities.

### 5.8 Shared Dataset Dictionary

```python
datasets = {
    "train": (X_train, y_train),
    "val": (X_val, y_val),
    "test": (X_test, y_test)
}
```

Held-out reference routes must be supplied separately using `test_routes`.

### 5.9 NumPy-to-PyTorch Conversion

Member 4 is responsible for preparing TensorDatasets and DataLoaders.

| Data | NumPy Type | PyTorch Type |
|---|---|---|
| Features | np.float32 | torch.float32 |
| Labels | np.int64 | torch.long |
| Visited mask | Binary feature values | torch.bool |

Batch shapes:

```text
Features:     (B, 400)
Labels:       (B,)
Model logits: (B, 100)
Visited mask: (B, 100)
```

The final batch may contain fewer samples than the configured batch size.

Member 4 places the model on the selected device. Member 3 transfers training and evaluation batches to that device.

---

## 6. Shared Function Contracts

The following signatures are interface specifications, not completed implementations.

### 6.1 Member 1 — data_loader.py

```python
def load_distance_matrix(
    file_path: str
) -> np.ndarray:
    ...
```

Returns the original numerical distance matrix as a NumPy float64 array.

Raises:

- `FileNotFoundError` for a missing file.
- `ValueError` for invalid CSV content or incorrect city labels.
- `OSError` for other file-access failures.

### 6.2 Member 1 — preprocessing.py

```python
def validate_distance_matrix(
    matrix: np.ndarray,
    expected_cities: int = 100
) -> None:
    ...


def normalize_distance_matrix(
    matrix: np.ndarray
) -> np.ndarray:
    ...


def encode_state(
    current_city: int,
    visited: np.ndarray,
    normalized_matrix: np.ndarray,
    start_city: int
) -> np.ndarray:
    ...
```

Contracts:

- `validate_distance_matrix()` returns None when validation succeeds.
- `normalize_distance_matrix()` returns a float32 matrix.
- `encode_state()` returns a float32 vector with 400 features.
- Invalid matrices, zero normalization denominators and invalid routing states raise `ValueError`.
- The original input matrix must not be modified.

### 6.3 Member 1 — routing.py

```python
def nearest_neighbor(
    matrix: np.ndarray,
    start_city: int
) -> list[int]:
    ...


def two_opt(
    matrix: np.ndarray,
    route: list[int]
) -> list[int]:
    ...


def generate_reference_routes(
    matrix: np.ndarray
) -> list[list[int]]:
    ...


def split_routes(
    routes: list[list[int]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42
) -> tuple[
    list[list[int]],
    list[list[int]],
    list[list[int]]
]:
    ...


def generate_training_data(
    routes: list[list[int]],
    normalized_matrix: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    ...


def predict_route(
    predictor: Callable[[np.ndarray], np.ndarray],
    normalized_matrix: np.ndarray,
    start_city: int
) -> list[int]:
    ...
```

Contracts:

- `nearest_neighbor()` returns a complete valid route.
- `two_opt()` returns a route whose distance does not exceed the original route distance.
- `two_opt()` must not modify the input route.
- `generate_reference_routes()` provisionally generates one reference route for each starting city.
- `split_routes()` returns training, validation and testing routes in that order.
- `generate_training_data()` returns the feature matrix X and target vector y.
- `predict_route()` returns a complete valid route using model prediction scores.

The predictor callable must accept a NumPy float32 vector of shape `(400,)` and return 100 finite raw prediction scores as a NumPy float32 array.

Visited cities must be excluded before selecting the next city.

Equal-score and equal-distance choices should use a consistent lowest-index tie-breaking rule.

Invalid input states, invalid predictor output and insufficient route groups raise `ValueError`.

### 6.4 Member 1 — route_utils.py

```python
def validate_route(
    route: list[int],
    num_cities: int = 100
) -> bool:
    ...


def calculate_route_distance(
    matrix: np.ndarray,
    route: list[int]
) -> float:
    ...


def evaluate_route(
    matrix: np.ndarray,
    predicted_route: list[int],
    reference_route: list[int]
) -> dict:
    ...
```

The evaluation dictionary must contain:

```python
{
    "is_valid": bool,
    "predicted_distance": float | None,
    "reference_distance": float,
    "distance_gap": float | None,
    "relative_gap_percent": float | None
}
```

Definitions:

```text
distance_gap =
    predicted_distance - reference_distance

relative_gap_percent =
    (distance_gap / reference_distance) × 100
```

Rules:

- Invalid routes cause `validate_route()` to return False.
- Invalid routes passed to distance calculation raise `ValueError`.
- Invalid reference routes raise `ValueError`.
- Valid predicted and reference routes must have the same starting city.
- Invalid predicted routes produce `is_valid=False` and unavailable prediction metrics set to None.
- A zero reference distance produces a relative gap of None.
- Negative distance gaps are permitted when the predicted route improves upon the reference route.
- Reference-route gaps must not be described as global optimality gaps.

### 6.5 Member 2 — mlp_model.py

```python
class MLPModel(nn.Module):

    def __init__(
        self,
        input_size: int = 400,
        hidden_sizes: tuple[int, ...] = (128, 64),
        output_size: int = 100
    ) -> None:
        ...

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        ...


def predict_scores(
    model: nn.Module,
    features: np.ndarray
) -> np.ndarray:
    ...
```

Proposed architecture:

```text
Input:       400 features
Hidden 1:    128 neurons + ReLU
Hidden 2:     64 neurons + ReLU
Output:      100 raw logits
```

With fully connected layers and biases, the proposed architecture contains 66,084 trainable parameters.

The forward function accepts `(B, 400)` float32 tensors and returns `(B, 100)` float32 raw logits.

Softmax must not be applied before Cross-Entropy loss.

The prediction adapter must:

- Accept a NumPy feature vector of shape `(400,)`.
- Convert it into a tensor of shape `(1, 400)`.
- Use the model's current computing device.
- Perform inference without gradient calculation.
- Return 100 finite raw scores as a NumPy float32 array.
- Restore the model's previous training or evaluation mode.

Invalid shapes raise `ValueError`. Non-finite model outputs raise `FloatingPointError`.

### 6.6 Member 2 — loss.py

```python
def mask_visited_logits(
    logits: torch.Tensor,
    visited_mask: torch.Tensor
) -> torch.Tensor:
    ...


def calculate_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    visited_mask: torch.Tensor
) -> torch.Tensor:
    ...
```

Input contract:

| Parameter | Shape | Data Type |
|---|---|---|
| logits | (B, 100) | torch.float32 |
| targets | (B,) | torch.long |
| visited_mask | (B, 100) | torch.bool |

Mask interpretation:

```text
True  = already visited
False = available city
```

Visited logits must be replaced with negative infinity for classification and selection purposes.

The loss function returns a scalar mean Cross-Entropy loss tensor.

Gradient calculation must remain available during training.

Invalid shapes, invalid target indices, already-visited targets and all-visited classification states raise `ValueError`.

### 6.7 Member 3 — optimizers.py

```python
def create_optimizer(
    name: str,
    model: nn.Module,
    learning_rate: float,
    optimizer_params: dict | None = None
) -> torch.optim.Optimizer:
    ...
```

Accepted optimizer identifiers:

```text
sgd
sgd_momentum
adam
rmsprop
adagrad
```

Rules:

- Every call must return a fresh optimizer instance.
- Learning rates must be positive and finite.
- Optimizer-specific parameters must follow the shared configuration.
- The optional parameter dictionary must not contain a duplicate `lr` value.
- Unsupported names or invalid parameters raise `ValueError`.
- Optimizer state must not be reused across independent experiments.

The use of PyTorch built-in optimizers remains subject to lecturer confirmation.

### 6.8 Member 3 — trainer.py

```python
def train_model(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int
) -> dict[str, list[float]]:
    ...


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader
) -> dict[str, float]:
    ...
```

Training history contract:

```python
{
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": [],
    "epoch_time": []
}
```

Each list must contain one value per completed epoch.

Evaluation contract:

```python
{
    "loss": float,
    "accuracy": float
}
```

Rules:

- Training updates the supplied model in place.
- Training returns history, not a replacement model.
- Evaluation must not update model parameters.
- Evaluation must restore the previous model mode.
- Loss must be averaged using sample counts.
- Accuracy must be calculated using masked predictions.
- Accuracy must be stored as a fraction between zero and one.
- Epoch time must be measured in seconds.
- Invalid epoch counts, empty DataLoaders and invalid batch shapes raise `ValueError`.
- Non-finite raw logits or loss values raise `FloatingPointError`.

### 6.9 Member 4 — benchmark.py

```python
def run_benchmark(
    distance_matrix: np.ndarray,
    normalized_matrix: np.ndarray,
    datasets: dict,
    test_routes: list[list[int]],
    config: dict
) -> dict:
    ...


def save_benchmark_results(
    results: dict,
    output_dir: str = "results"
) -> None:
    ...
```

Result dictionary:

```python
{
    "training_history": [],
    "benchmark_summary": [],
    "route_evaluation": [],
    "experiment_config": {}
}
```

Each result list must contain row dictionaries matching the agreed result schemas.

Member 4 must use the datasets supplied by Member 1 without independently regenerating dataset splits.

Invalid global inputs or configurations must raise `ValueError` before experiments begin.

Individual experiment failures must be recorded without fabricating results.

### 6.10 Member 4 — visualization.py

```python
def plot_accuracy_comparison(
    history_df: pd.DataFrame,
    output_dir: str
) -> None:
    ...


def plot_loss_comparison(
    history_df: pd.DataFrame,
    output_dir: str
) -> None:
    ...


def plot_execution_time_comparison(
    summary_df: pd.DataFrame,
    output_dir: str
) -> None:
    ...


def plot_test_accuracy_comparison(
    summary_df: pd.DataFrame,
    output_dir: str
) -> None:
    ...


def plot_route_distance_comparison(
    summary_df: pd.DataFrame,
    output_dir: str
) -> None:
    ...


def plot_route_validity_comparison(
    summary_df: pd.DataFrame,
    output_dir: str
) -> None:
    ...


def generate_all_plots(
    results_dir: str = "results"
) -> None:
    ...
```

Graphs must be generated from saved experimental results.

The standard figure directory is:

```text
results/figures/
```

Missing required columns raise `ValueError`.

Missing result files raise `FileNotFoundError`.

File-saving failures raise `OSError`.

---

## 7. Shared Masking Agreement

All components must use the same visited-city interpretation.

| Member | Responsibility |
|---|---|
| Member 1 | Encode visited cities and exclude them during route generation |
| Member 2 | Implement tensor masking and masked Cross-Entropy loss |
| Member 3 | Extract masks and apply them during training and evaluation |
| Member 4 | Ensure consistent masking across experiments |

The visited mask is extracted from:

```python
features[:, 100:200]
```

The extracted values must be converted into Boolean tensors.

The MLP forward function and prediction adapter return unmasked raw logits.

Training and evaluation use Member 2's tensor masking function.

Route generation uses the equivalent NumPy-based masking rule.

When all cities have been visited, routing must append the starting city without requesting another classification prediction.

---

## 8. Shared Configuration Contract

The shared configuration must be maintained in:

```text
src/config.py
```

Member 1 is responsible for maintaining this file with input from all members.

The configuration must use a single `CONFIG` dictionary as the source of experimental settings.

The following is the proposed configuration specification.

```python
CONFIG = {
    # Dataset
    "num_cities": 100,
    "train_ratio": 0.70,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    "normalization_method": "max",
    "reference_method": "nearest_neighbor_2opt",

    # Model
    "input_size": 400,
    "hidden_sizes": (128, 64),
    "output_size": 100,
    "activation": "relu",
    "loss_function": "cross_entropy",
    "use_visited_mask": True,
    "dropout_rate": 0.0,

    # Training
    "epochs": 100,
    "batch_size": 32,
    "random_seed": 42,
    "shuffle_train": True,
    "shuffle_val": False,
    "shuffle_test": False,
    "drop_last": False,
    "early_stopping": False,
    "num_workers": 0,
    "device": "cpu",

    # Optimizers
    "optimizers": (
        "sgd",
        "sgd_momentum",
        "adam",
        "rmsprop",
        "adagrad"
    ),

    "optimizer_params": {
        "sgd": {
            "lr": 0.01,
            "momentum": 0.0,
            "dampening": 0.0,
            "nesterov": False,
            "weight_decay": 0.0
        },
        "sgd_momentum": {
            "lr": 0.01,
            "momentum": 0.9,
            "dampening": 0.0,
            "nesterov": False,
            "weight_decay": 0.0
        },
        "adam": {
            "lr": 0.001,
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "weight_decay": 0.0
        },
        "rmsprop": {
            "lr": 0.001,
            "alpha": 0.99,
            "eps": 1e-8,
            "momentum": 0.0,
            "centered": False,
            "weight_decay": 0.0
        },
        "adagrad": {
            "lr": 0.01,
            "eps": 1e-10,
            "lr_decay": 0.0,
            "initial_accumulator_value": 0.0,
            "weight_decay": 0.0
        }
    },

    # Proposed tuning
    "learning_rate_candidates": (
        0.0001,
        0.001,
        0.01
    ),

    # Paths
    "data_path":
        "data/tsp_data_100_distance_matrix.csv",

    "results_dir": "results",
    "figures_dir": "results/figures",
    "report_dir": "report",
    "docs_dir": "docs",
    "tests_dir": "tests",

    # Timing
    "timing_unit": "seconds",
    "include_validation_time": False
}
```

### 8.1 Configuration Rules

- All experiments must use the same model architecture.
- Input and output dimensions must match the number of cities.
- Configuration values must be passed explicitly to consuming functions where applicable.
- Default function parameters must remain consistent with the shared configuration.
- Shared default settings must not be mutated during individual experiments.
- Optimizer parameter dictionaries must be copied before modification.
- The learning rate must be removed from the copied optimizer parameter dictionary and passed separately to `create_optimizer()`.
- Repository-relative paths must be resolved consistently using the repository root.
- Personal computer paths must not be hard-coded.
- Settings that are not configurable in Version 0.1, including activation, dropout and masking, must retain their specified values. Unsupported changes require an interface revision.

### 8.2 Learning Rate Selection

The listed learning rates are provisional baseline values.

If learning rate tuning is performed:

- All optimizers must receive the same candidate count and tuning budget.
- The same training and validation datasets must be used.
- The same initial model state and batch ordering must be used.
- Validation accuracy is the proposed primary selection metric.
- Lower validation loss is the proposed tie-breaker.
- The final test dataset must not be used for tuning.
- Selected learning rates must be recorded.
- Final benchmarking must start from fresh model and optimizer states.

The tuning epoch budget must be agreed before tuning begins.

---

## 9. Fair Experimental Comparison

All five optimizers must be evaluated using controlled experimental conditions.

The following must remain consistent:

- Dataset splits.
- Model architecture.
- Initial weights and biases.
- Number of epochs.
- Batch size.
- Training batch ordering.
- Loss function.
- Visited-city masking.
- Hardware and computing device.
- Timing methodology.
- Evaluation methodology.
- Hyperparameter selection protocol.

Member 4 must create an independent copy of the initial model state.

Each optimizer experiment must begin with a fresh model restored to that state and a fresh optimizer.

The final fixed-epoch model must be used for evaluation unless the team approves a different consistent protocol.

Python, NumPy and PyTorch random seeds must be controlled where applicable.

DataLoader random generators must be reset consistently.

A single-seed experiment does not establish statistical significance. Additional seeds may be used if time and resources permit, with the result schemas extended accordingly.

---

## 10. Execution Time Measurement

Training execution time must be measured using:

```python
time.perf_counter()
```

Timing unit:

```text
Seconds
```

Included operations:

- Batch loading.
- Device transfer.
- Forward propagation.
- Masking.
- Loss calculation.
- Backward propagation.
- Optimizer updates.
- Training metric calculation.

Excluded operations:

- Validation.
- Final test evaluation.
- Route evaluation.
- Graph generation.
- CSV writing.
- Model initialization and dataset preparation.

If CUDA is used, appropriate device synchronization must be applied at timing boundaries.

Mean epoch time is the sum of training epoch times divided by the number of completed epochs.

Total training time is the sum of training epoch times.

Total training time must not be described as complete end-to-end benchmark execution time.

---

## 11. Shared Result Schemas

### 11.1 training_history.csv

Required columns:

```text
optimizer
epoch
train_loss
train_accuracy
val_loss
val_accuracy
epoch_time
```

Epoch numbering begins at 1.

For five successful experiments of 100 epochs each, the file should contain 500 data rows.

### 11.2 benchmark_summary.csv

Required columns:

```text
optimizer
status
error_message
test_accuracy
test_loss
final_train_loss
mean_epoch_time
total_training_time
route_validity_rate
mean_route_distance
mean_relative_gap
total_routes
valid_routes
relative_gap_count
```

For a single-seed benchmark, one summary row must be produced for each optimizer, including failed experiments.

Accepted status values:

```text
success
failed
```

Successful experiments have no error message.

Unavailable numerical values must be represented as missing values rather than zero.

### 11.3 route_evaluation.csv

Required columns:

```text
optimizer
route_id
start_city
is_valid
predicted_distance
reference_distance
distance_gap
relative_gap_percent
```

The same held-out reference routes and starting cities must be used for every optimizer.

### 11.4 Metric Definitions

| Metric | Definition |
|---|---|
| test_accuracy | Correct masked next-city predictions divided by test samples |
| test_loss | Sample-weighted mean masked Cross-Entropy loss |
| final_train_loss | Training loss from the final completed epoch of a successful experiment |
| mean_epoch_time | Mean training execution time per epoch |
| total_training_time | Sum of training epoch times |
| route_validity_rate | Number of valid predicted routes divided by attempted routes |
| mean_route_distance | Mean distance of valid predicted routes |
| mean_relative_gap | Mean defined relative gap percentages |
| total_routes | Number of attempted route predictions |
| valid_routes | Number of valid predicted routes |
| relative_gap_count | Number of valid, defined relative gap measurements |

Accuracy and route validity rates must be stored as fractions between zero and one.

Relative gaps must be stored as percentages.

Distance values must use the original distance matrix units.

If no valid observations exist for a mean metric, the result must be missing rather than zero.

### 11.5 experiment_config.json

The experiment configuration must record:

- Actual model architecture.
- Actual epoch count and batch size.
- Random seed.
- Selected optimizer parameters.
- Learning rate selection protocol.
- Actual dataset split sizes.
- Resolved computing device.
- Relevant hardware details.
- Python and library versions.
- Timing methodology.
- Reference route generation method.
- Normalization method.
- Experimental failures and their context where applicable.

---

## 12. Visualization Requirements

The following graphs must be generated from experimental results.

| Graph | Filename |
|---|---|
| Combined validation accuracy versus epochs | accuracy_comparison.png |
| Combined training loss versus epochs | loss_comparison.png |
| Training execution time comparison | execution_time_comparison.png |
| Final test accuracy comparison | test_accuracy_comparison.png |
| Mean route distance comparison | route_distance_comparison.png |
| Route validity comparison | route_validity_comparison.png |

All figures must:

- Have descriptive titles.
- Include labelled axes and units.
- Identify the compared optimizers.
- Use consistent optimizer labels.
- Distinguish unavailable results from zero values.
- Avoid presenting mock results as actual experiments.

Validation classification accuracy is the proposed success-rate metric for the combined epoch graph. Route validity is reported separately.

---


## 13. Independent Development Agreement

Members may develop their assigned components independently without waiting for other members to complete their implementations, subject to the development authorization requirements.

All development activities must follow the implementation categories defined in the Revised Development Plan.

### 13.1 Implementation Categories

| Category | Description | Authorization Requirement |
|---|---|---|
| Category A | Low-risk independent implementation | Team agreement and establishment of the reviewed documentation baseline |
| Category B | Provisional experimental implementation | Team agreement, reviewed documentation baseline and documented experimental scope |
| Category C | Deferred implementation and final experiments | Relevant technical decisions reviewed, dependencies available and team authorization obtained |

Category A activities may begin without waiting for lecturer clarification once the required team authorization has been obtained.

Category B activities must remain modular, configurable and replaceable if subsequent lecturer feedback or technical findings require changes.

Category C activities must remain deferred until their relevant technical decisions, dependencies, testing requirements and academic risks have been addressed.

The detailed task classification for each member is defined in `REVISED_DEVELOPMENT_PLAN.md`.

### 13.2 Independent Testing Components

Members may use temporary mock components to develop and test their assigned functionality independently.

| Member | Temporary Testing Component |
|---|---|
| Member 1 | Mock predictor returning 100 finite scores |
| Member 2 | Mock feature arrays and valid target labels |
| Member 3 | Mock model, loss interface and DataLoaders |
| Member 4 | Mock datasets, training histories and evaluation results |

Mock components must follow the applicable shared interface contracts.

Mock data must contain valid shapes, data types and routing states.

Mock components must remain within testing infrastructure or clearly identified development-only locations.

Mock components must not replace real components in the final system.

Mock experimental results must never be submitted as actual coursework findings.

### 13.3 Independent Development Rules

All members must:

- Work within their assigned responsibilities and feature branches.
- Follow the authorized implementation scope.
- Follow the shared function signatures and data contracts.
- Use mock dependencies when actual dependencies are unavailable.
- Avoid modifying another member's assigned files without coordination.
- Develop and execute relevant independent unit tests.
- Document assumptions, limitations and experimental decisions.
- Maintain the required AI Tool Use Log.
- Communicate proposed shared interface changes before implementation.

### 13.4 Dependency Management

The absence of another member's completed implementation must not unnecessarily block authorized independent development.

Temporary dependencies must be replaceable with the actual components during integration.

Any change affecting another member's implementation must follow the Change Management procedure defined in Section 23.

Actual component compatibility must be verified through cross-member interface tests before final integration.

### 13.5 Development Restrictions

Independent development does not authorize members to:

- Treat provisional technical decisions as formally approved.
- Begin deferred implementation without the required authorization.
- Change shared interfaces without team coordination and approval.
- Merge unreviewed changes into the main branch.
- Present mock or experimental results as final coursework findings.
- Claim lecturer approval that has not been received.

Independent development must remain consistent with the official coursework assessment brief and subsequent lecturer instructions.

---

## 14. Testing Agreement

The proposed testing framework is `pytest`.

### 14.1 Member 1 Tests

- [ ] Load the actual CSV correctly.
- [ ] Validate matrix dimensions and city labels.
- [ ] Reject invalid distance values.
- [ ] Verify symmetry and zero diagonal.
- [ ] Verify normalization.
- [ ] Verify exact feature ordering.
- [ ] Generate valid Nearest Neighbor routes.
- [ ] Verify that 2-opt does not increase route distance.
- [ ] Prevent equivalent-route leakage.
- [ ] Verify dataset shapes and target labels.
- [ ] Generate complete routes using a mock predictor.
- [ ] Verify distance and relative gap calculations.

### 14.2 Member 2 Tests

- [ ] Verify model input and output dimensions.
- [ ] Verify the expected parameter count.
- [ ] Verify raw output logits.
- [ ] Verify visited-city masking.
- [ ] Reject invalid target labels.
- [ ] Reject all-visited classification states.
- [ ] Verify finite loss for valid inputs.
- [ ] Verify backward propagation.
- [ ] Verify prediction adapter output.
- [ ] Verify model-mode restoration.

### 14.3 Member 3 Tests

- [ ] Create all five optimizers.
- [ ] Reject unsupported optimizer names.
- [ ] Reject invalid learning rates.
- [ ] Verify optimizer-specific parameters.
- [ ] Verify training updates model parameters.
- [ ] Verify evaluation does not update parameters.
- [ ] Verify masked classification accuracy.
- [ ] Verify sample-weighted loss.
- [ ] Verify training history structure.
- [ ] Verify timing and error handling.

### 14.4 Member 4 Tests

- [ ] Validate datasets and configuration.
- [ ] Verify tensor conversion.
- [ ] Verify identical initial model parameters.
- [ ] Verify identical training batch ordering.
- [ ] Verify independent optimizer states.
- [ ] Verify final classification evaluation.
- [ ] Verify route evaluation.
- [ ] Verify CSV schemas.
- [ ] Verify experiment failure recording.
- [ ] Verify graph generation.
- [ ] Verify configuration recording.

### 14.5 Cross-Member Interface Tests

The shared interface tests must verify:

| Producer | Consumer | Expected Interface |
|---|---|---|
| Member 1 | Member 4 | Dataset dictionary and reference routes |
| Member 4 | Member 3 | PyTorch DataLoaders |
| Member 3 | Member 2 | Feature tensors |
| Member 2 | Member 3 | Raw logits and masked loss |
| Member 3 | Member 4 | Training history and evaluation metrics |
| Member 2 | Member 1 | Prediction score adapter |
| Member 1 | Member 4 | Route evaluation dictionary |

### 14.6 Test Commands

Individual test example:

```bash
python -m pytest tests/test_routing.py -v
```

Complete test suite:

```bash
python -m pytest tests/ -v
```

These commands apply after the relevant implementations and test files have been created.

---

## 15. Development and Integration Order

Development may proceed in parallel, subject to the authorization requirements defined in Section 13 and the Revised Development Plan.

The project must follow the development phases described below.

### 15.1 Phase 0 — Planning and Team Agreement

1. Complete the review of the Shared Interface Agreement.
2. Review the Lecture-Based Technical Review.
3. Review the Revised Development Plan.
4. Resolve outstanding team review concerns.
5. Update the relevant GitHub Issues.
6. Obtain team agreement on the authorized development scope.
7. Merge the reviewed documentation pull request.
8. Synchronize all feature branches with the approved documentation baseline.

### 15.2 Phase 1 — Low-Risk Independent Implementation

1. Establish the shared configuration and software dependencies.
2. Begin authorized Category A implementation.
3. Develop assigned components independently.
4. Use mock dependencies where necessary.
5. Execute relevant independent unit tests.
6. Document implementation decisions and maintain the AI Tool Use Log.

All four members may work in parallel during this phase.

Lecturer clarification is not a prerequisite for authorized Category A activities.

### 15.3 Phase 2 — Provisional Experimental Implementation

1. Begin authorized Category B implementation.
2. Investigate provisional technical approaches.
3. Evaluate the feasibility of reference route generation.
4. Investigate dataset splitting and equivalent-route leakage.
5. Test experimental model, loss and optimizer configurations.
6. Test experimental benchmarking components.
7. Record findings, limitations and unresolved technical concerns.

Experimental components must remain modular and replaceable.

Experimental results must be clearly distinguished from final coursework results.

### 15.4 Phase 3 — Technical Design Review

Before final integration:

1. Review lecturer feedback, if available.
2. Review the findings from provisional experiments.
3. Verify dataset preparation and splitting feasibility.
4. Resolve outstanding technical decisions.
5. Review the compatibility of shared interfaces.
6. Update the shared configuration where necessary.
7. Review relevant academic and implementation risks.
8. Obtain team authorization for the applicable Category C activities.

If lecturer clarification remains unavailable, the team must explicitly assess and document the academic risks before proceeding with affected deferred activities.

The absence of lecturer feedback must not be represented as lecturer approval.

### 15.5 Phase 4 — System Integration

Final integration should follow this dependency order:

1. Integrate Member 1's data and routing components.
2. Integrate Member 2's MLP and loss components.
3. Integrate Member 3's optimizers and training components.
4. Integrate Member 4's benchmarking and visualization components.
5. Execute cross-member interface tests.
6. Execute integration tests.
7. Execute an end-to-end smoke test.
8. Resolve identified integration errors.
9. Verify readiness for final benchmark experiments.

Members 1 and 2 may integrate in either order where their components do not depend on each other.

All integrated components must follow the reviewed shared interface contracts.

### 15.6 Smoke Test Configuration

| Setting | Proposed Value |
|---|---|
| Epochs | 2 |
| Batch size | 32 |
| Optimizers | All five |
| Dataset | Valid reduced subset |
| Model architecture | 400–128–64–100 |
| Random seed | 42 |

The smoke test verifies system functionality and component compatibility.

The model architecture must match the reviewed shared configuration.

The reduced dataset must satisfy the applicable data contracts.

Smoke test results must be stored separately from final experimental results.

Successful smoke testing does not establish final model performance.

### 15.7 Phase 5 — Final Benchmark Experiments

Final benchmark experiments may begin only after the required technical design and integration reviews have been completed.

1. Perform approved hyperparameter selection, where applicable.
2. Establish the final experimental configuration.
3. Verify identical initial model parameters.
4. Verify consistent experimental conditions.
5. Execute all five optimizer experiments.
6. Evaluate final classification performance.
7. Evaluate route quality and validity.
8. Generate the required result files and graphs.
9. Review and document the experimental findings.

The fair comparison requirements defined in Section 9 must be followed.

### 15.8 Phase 6 — Final Documentation and Submission

1. Complete the theoretical and computational complexity analysis.
2. Interpret the experimental results.
3. Document limitations and unresolved failures.
4. Complete the required coursework report.
5. Review the source code and supporting documentation.
6. Complete the AI Tool Use Log.
7. Verify all official coursework submission requirements.
8. Obtain final team agreement before submission.

---

## 16. Error Handling Agreement

| Error Condition | Expected Behaviour |
|---|---|
| Missing input file | FileNotFoundError |
| Invalid matrix | ValueError |
| Invalid dataset | ValueError |
| Invalid function input | ValueError |
| Unsupported optimizer | ValueError |
| Non-finite model logits | FloatingPointError |
| Non-finite loss | FloatingPointError |
| File access or writing failure | OSError |
| Invalid predicted route | Record invalid route |
| Insufficient distinct route groups | Stop preparation and review strategy |
| Failed optimizer experiment | Record failure and error message |

Invalid global inputs must be corrected before benchmarking begins.

A failure affecting an individual optimizer experiment may be recorded while other independent experiments continue.

Unexpected programming errors must retain diagnostic information and must not be silently ignored.

Failed experiments must not be represented as successful experiments.

Valid partial epoch records may be retained, provided they are clearly associated with the failed experiment.

---

## 17. Acceptance Criteria

### Member 1

- [ ] The actual dataset loads successfully.
- [ ] Shared data contracts are satisfied.
- [ ] Reference routes are valid.
- [ ] Dataset splits prevent equivalent-route leakage.
- [ ] Predicted routes satisfy route constraints.
- [ ] Route metrics use the original distance matrix.
- [ ] Relevant tests pass.

### Member 2

- [ ] The architecture matches the shared configuration.
- [ ] Forward and backward propagation function correctly.
- [ ] Masking and loss functions satisfy their contracts.
- [ ] Prediction adapter tests pass.
- [ ] Relevant tests pass.

### Member 3

- [ ] All five optimizers are supported.
- [ ] Training and evaluation function correctly.
- [ ] Training history follows the agreed schema.
- [ ] Evaluation does not modify model parameters.
- [ ] Relevant tests pass.

### Member 4

- [ ] Experimental conditions are controlled consistently.
- [ ] Classification and route evaluations are completed.
- [ ] Required CSV files are generated.
- [ ] Required graphs are generated.
- [ ] Actual experiment settings are recorded.
- [ ] Relevant tests pass.

### Complete System

- [ ] Cross-member interface tests pass.
- [ ] Integration tests pass.
- [ ] End-to-end smoke test passes.
- [ ] All five final optimizer experiments complete successfully, or unresolved failures are explicitly reviewed and documented.
- [ ] Experimental results are genuine and reproducible within documented limitations.
- [ ] Required technical analysis and coursework documentation are completed.

No arbitrary minimum classification accuracy is imposed by this agreement.

---


## 18. Git Collaboration Agreement

All members must work on their assigned feature branches.

Direct development commits to the main branch must be avoided.

Changes must be integrated through reviewed pull requests.

All development activities must follow the authorization requirements defined in Section 13 and the Revised Development Plan.

### 18.1 Branch Assignments

| Branch | Responsible Member |
|---|---|
| `main` | Shared integration branch |
| `feature/data-routing` | Member 1 |
| `feature/mlp-model` | Member 2 |
| `feature/optimizers` | Member 3 |
| `feature/benchmarking` | Member 4 |
| `docs/shared-interface-agreement` | Member 1, with team review |

Members must not modify another member's assigned branch without coordination.

### 18.2 Documentation Baseline

Before authorized implementation begins:

1. Review the Shared Interface Agreement.
2. Review the Lecture-Based Technical Review.
3. Review the Revised Development Plan.
4. Resolve outstanding documentation review concerns.
5. Update the relevant GitHub Issues.
6. Obtain team agreement on the authorized development scope.
7. Merge the reviewed documentation pull request into `main`.
8. Synchronize all feature branches with the updated `main` branch.

The reviewed documentation baseline does not constitute formal lecturer approval of unresolved technical decisions.

### 18.3 Development Workflow

Each member must:

1. Confirm that the assigned implementation activity is authorized.
2. Synchronize the assigned feature branch with the reviewed baseline.
3. Select an authorized task from the assigned GitHub Issue.
4. Implement the assigned functionality.
5. Execute relevant independent tests.
6. Update the required documentation and AI Tool Use Log.
7. Commit changes with descriptive commit messages.
8. Push changes to the assigned remote feature branch.
9. Create a pull request when the relevant implementation scope is ready for review.
10. Resolve review feedback and merge conflicts.
11. Merge changes only after the applicable review and approval requirements have been satisfied.

Members must coordinate changes to shared files with the responsible owner.

Force-pushing shared branches should be avoided.

### 18.4 GitHub Project Board Workflow

| Status | Meaning |
|---|---|
| Backlog | Task identified but not yet ready for authorized implementation |
| Ready | Task reviewed and authorized for implementation |
| In progress | Authorized implementation is currently underway |
| In review | Relevant implementation is ready for review |
| Done | All applicable acceptance criteria have been satisfied |

Members must keep their assigned GitHub Issues and Project Board statuses consistent with actual development progress.

Completion of Category A activities alone does not constitute completion of an entire member's assigned issue.

An issue must not be closed while required Category B or Category C activities remain incomplete.

### 18.5 Pull Request Requirements

- [ ] Correct feature branch used.
- [ ] Related GitHub Issue linked.
- [ ] Implementation scope authorized.
- [ ] Assigned functionality within the pull request scope completed.
- [ ] Relevant unit tests passed.
- [ ] Shared interfaces followed.
- [ ] Provisional experimental changes clearly identified.
- [ ] No unrelated files modified.
- [ ] No virtual environments committed.
- [ ] No temporary files committed.
- [ ] No credentials or secrets committed.
- [ ] No mock results presented as final experimental results.
- [ ] Relevant documentation updated.
- [ ] AI Tool Use Log updated.
- [ ] At least one other member reviewed and approved the changes.
- [ ] Outstanding review concerns resolved.
- [ ] Merge conflicts resolved.

Additional team approval must be obtained where changes affect shared interfaces or unresolved technical decisions.

### 18.6 Collaboration Restrictions

Members must not:

- Begin unauthorized implementation activities.
- Merge unreviewed changes into `main`.
- Modify shared interfaces without team approval.
- Close incomplete GitHub Issues.
- Treat provisional experimental components as finalized components.
- Overwrite another member's work without coordination.
- Claim lecturer approval that has not been received.

All members must follow the Change Management procedure defined in Section 23 when proposing changes to shared technical contracts.

---


## 19. Shared File Ownership

Shared files and directories must have clearly identified owners to minimize conflicting changes and maintain consistency across the project.

| File or Directory | Responsible Member |
|---|---|
| `README.md` | Member 1 |
| `requirements.txt` | Member 1, with team input |
| `src/config.py` | Member 1 |
| `src/main.py` | Member 4 |
| `docs/SHARED_INTERFACE_AGREEMENT.md` | Member 1, with team review |
| `docs/LECTURE_BASED_TECHNICAL_REVIEW.md` | Member 1, with team input |
| `docs/REVISED_DEVELOPMENT_PLAN.md` | Member 1, with team approval |
| Individual test files | Assigned component owner |
| Shared interface tests | Member 1, with team input |
| Integration and end-to-end tests | Member 4, with team input |
| `results/` | Member 4 |
| `report/` | All members |

### 19.1 Ownership Responsibilities

The responsible owner must:

- Coordinate changes to assigned shared files.
- Maintain consistency with the reviewed documentation baseline.
- Communicate proposed changes to affected team members.
- Ensure that approved changes are reflected in the relevant documentation.
- Prevent unauthorized changes to shared technical contracts.
- Resolve inconsistencies through team discussion and review.

### 19.2 Documentation Maintenance

The three shared planning documents must remain consistent throughout development.

Changes arising from lecturer feedback, experimental findings or team decisions must be reflected in the relevant documents and GitHub Issues.

All members must contribute relevant technical information concerning their assigned responsibilities.

### 19.3 Ownership Limitations

Ownership represents responsibility for coordinating changes.

It does not prevent approved contributions from other members.

File ownership does not authorize unilateral changes to shared interfaces, development policies or unresolved technical decisions.

All changes affecting shared contracts must follow the Change Management procedure defined in Section 23.

---

## 20. Documentation and Academic Requirements

Each member must document their assigned contribution.

The team should maintain records covering:

- Problem formulation.
- Data preprocessing.
- Reference route generation.
- Model architecture.
- Loss function selection.
- Optimizer update rules.
- Experimental methodology.
- Classification performance.
- Route quality.
- Execution time analysis.
- Computational complexity.
- Limitations and findings.

Computational complexity responsibilities:

| Member | Analysis Area |
|---|---|
| Member 1 | Preprocessing, reference routing and route generation |
| Member 2 | MLP forward and backward propagation |
| Member 3 | Optimizer parameter update complexity |
| Member 4 | Comparison of theoretical complexity and empirical results |

All members must maintain their AI Tool Use Log, including prompts and complete outputs where required by the coursework instructions.

The final report and submission must follow the official assessment brief and lecturer instructions.

---

## 21. Known Limitations

The proposed system currently uses one supplied distance matrix.

Consequently:

- Performance on held-out routes from the same matrix does not establish generalization to unseen distance matrices.
- Different starting cities may produce equivalent reference tours.
- The number of distinct route groups may be insufficient for the proposed dataset split.
- Heuristic reference routes are not guaranteed to be globally optimal.
- Classification accuracy does not necessarily correspond to route quality.
- A single random seed does not establish statistical significance.
- Identical seeds do not guarantee identical results across different hardware and software environments.
- Proposed learning rates and architecture have not yet been experimentally validated.

These limitations must be acknowledged in the final analysis.

---


## 22. Pending Lecturer Confirmation

The following technical decisions remain provisional and are awaiting lecturer clarification.

### 22.1 Outstanding Technical Decisions

- [ ] Whether next-unvisited-city classification is an acceptable MLP formulation.
- [ ] Whether Nearest Neighbor and 2-opt may be used to generate reference training labels.
- [ ] Whether different starting cities are sufficient or additional synthetic datasets should be generated.
- [ ] Whether PyTorch built-in optimizers are acceptable or manual optimizer implementations are required.

These decisions must not be represented as formally approved by the lecturer.

### 22.2 Current Proposed Approach

| Technical Decision | Proposed Approach | Status |
|---|---|---|
| MLP problem formulation | Next-unvisited-city classification | Provisional |
| Reference route generation | Nearest Neighbor and 2-opt | Provisional |
| Dataset generation | Multiple starting cities with feasibility and leakage analysis | Provisional |
| Optimizer implementation | PyTorch built-in optimizers through a modular optimizer interface | Provisional |

The theoretical justification and limitations of these approaches are documented in `LECTURE_BASED_TECHNICAL_REVIEW.md`.

### 22.3 Development While Awaiting Lecturer Clarification

The absence of lecturer clarification does not require all development activities to remain suspended.

Following team agreement and establishment of the reviewed documentation baseline:

- Category A activities may begin within the authorized low-risk scope.
- Category B activities may begin within an agreed experimental scope.
- Experimental components must remain modular, configurable and replaceable.
- Category C activities must remain deferred until their relevant authorization requirements have been satisfied.

The detailed implementation categories and authorization requirements are defined in Section 13 and `REVISED_DEVELOPMENT_PLAN.md`.

### 22.4 Handling Lecturer Feedback

When lecturer feedback becomes available, the team must:

1. Record the received clarification.
2. Identify the affected technical decisions.
3. Identify the affected members, components and shared interfaces.
4. Assess the impact on existing implementations.
5. Discuss and agree on the required changes.
6. Update the relevant shared documentation.
7. Update the affected GitHub Issues.
8. Modify the affected implementations where necessary.
9. Repeat the relevant unit, interface and integration tests.

The agreement must be revised if lecturer feedback changes the proposed approach.

All changes must follow the Change Management procedure defined in Section 23.

### 22.5 Procedure if Lecturer Clarification Remains Unavailable

If lecturer clarification remains unavailable during the technical design review, the team must:

- Review the official coursework assessment brief.
- Review the relevant lecture materials.
- Evaluate findings from provisional experiments.
- Identify unresolved technical and academic risks.
- Document the justification for the selected approach.
- Obtain explicit team agreement before proceeding with affected deferred activities.

Team agreement does not replace formal lecturer approval.

Any subsequent lecturer instructions must take precedence over conflicting provisional team decisions.

The absence of a lecturer response must never be interpreted as automatic approval.

---

## 23. Change Management

Any proposed change affecting a shared interface must include:

1. The affected function, data structure or configuration.
2. The reason for the change.
3. The affected team members.
4. Required changes to tests and documentation.
5. Team approval before implementation.

Approved changes must be reflected in this document and the affected GitHub Issues.

---


## 24. Team Approval

This document remains provisional until the required team reviews have been completed and the applicable development scope has been agreed upon.

### 24.1 Documents Requiring Team Review

All four members must review the following documents:

- `SHARED_INTERFACE_AGREEMENT.md`
- `LECTURE_BASED_TECHNICAL_REVIEW.md`
- `REVISED_DEVELOPMENT_PLAN.md`

Members must review their assigned responsibilities, shared interfaces, implementation categories, dependencies and authorization requirements.

### 24.2 Current Team Review Status

| Member | Review Status | Final Agreement |
|---|---|---|
| Member 1 | Initial self-review completed; revised documents pending final review | Pending |
| Member 2 — Tharani | Pending | Pending |
| Member 3 — Jayen | Pending | Pending |
| Member 4 — Nadun | Pending | Pending |

Review statuses must be updated only when the corresponding review or agreement has actually been completed.

### 24.3 Team Approval Requirements

Before establishing the reviewed documentation baseline, all members must:

- Review the three shared planning documents.
- Confirm their assigned responsibilities.
- Review the applicable shared technical interfaces.
- Review their assigned implementation categories.
- Identify technical concerns and implementation risks.
- Communicate required changes.
- Resolve outstanding review concerns.
- Confirm agreement on the authorized development scope.

Team agreement must be recorded through GitHub review comments, pull request approvals or another documented team decision.

### 24.4 Development Authorization Status

| Development Category | Current Status |
|---|---|
| Category A — Low-risk independent implementation | Pending team authorization |
| Category B — Provisional experimental implementation | Pending team authorization |
| Category C — Deferred implementation and final experiments | Deferred |

Category A and Category B activities may begin only after the applicable authorization requirements have been satisfied and the reviewed documentation baseline has been established.

Category C activities require additional technical design review, dependency verification, testing and explicit team authorization.

### 24.5 Documentation Baseline Approval

The documentation pull request must remain open until the required reviews have been completed and outstanding concerns have been resolved.

Following documented team agreement, the reviewed documentation may be merged into the main branch.

All members must synchronize their assigned feature branches with the reviewed documentation baseline before beginning authorized implementation.

### 24.6 Limitations of Team Approval

Team approval establishes an agreed development baseline.

It does not:

- Constitute formal lecturer approval.
- Automatically resolve outstanding technical decisions.
- Authorize all deferred implementation activities.
- Establish the correctness of untested components.
- Authorize final benchmark experiments before the required design and integration reviews.

Unresolved technical decisions must remain explicitly identified as provisional until appropriately reviewed and resolved.

### 24.7 Approval Record Maintenance

The approval record must be updated whenever:

- A member completes a document review.
- A member confirms agreement on the development scope.
- An implementation category receives authorization.
- Lecturer clarification affects an existing decision.
- A significant technical change requires renewed team approval.

Approval records must reflect actual decisions and must not contain assumed or unverified approvals.

---


## 25. Version History

| Version | Description | Status |
|---|---|---|
| 0.1 | Initial consolidated Shared Interface Agreement | Provisional |
| 0.2 | Revised agreement aligned with the Lecture-Based Technical Review and Revised Development Plan | Provisional — Pending Team Approval and Lecturer Clarification |

### 25.1 Version 0.2 Revision Summary

The following sections were updated:

- Document header and version information.
- Section 1 — Purpose.
- Section 4 — Repository Structure.
- Section 13 — Independent Development Agreement.
- Section 15 — Development and Integration Order.
- Section 18 — Git Collaboration Agreement.
- Section 19 — Shared File Ownership.
- Section 22 — Pending Lecturer Confirmation.
- Section 24 — Team Approval.
- Section 25 — Version History.

### 25.2 Main Changes

Version 0.2 introduces:

- References to the supporting planning documents.
- Category A, B and C implementation classifications.
- Development authorization requirements.
- Revised development and integration phases.
- Documentation baseline approval requirements.
- Updated GitHub collaboration procedures.
- Updated shared file ownership responsibilities.
- Procedures for development while awaiting lecturer clarification.
- Updated team review and approval requirements.

### 25.3 Technical Contract Preservation

Version 0.2 primarily updates development policies, coordination procedures and authorization requirements.

Existing technical contracts remain unchanged, including:

- Distance matrix requirements.
- Data types and feature dimensions.
- Function signatures.
- Model input and output contracts.
- Optimizer interfaces.
- Shared configuration values.
- Experimental result schemas.
- Evaluation metrics.
- Testing and acceptance requirements.

Unresolved technical decisions remain provisional.

### 25.4 Future Revisions

Subsequent revisions must record:

- The updated document version.
- The reason for the revision.
- Affected technical contracts or development policies.
- Relevant lecturer feedback or team decisions.
- Required implementation and testing changes.
- Applicable approval status.

All revisions must follow the Change Management procedure defined in Section 23.

---
**End of Shared Interface Agreement — Version 0.2**