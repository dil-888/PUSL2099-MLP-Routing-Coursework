# Shared Interface Agreement

## PUSL2099 — Algorithms for Machine Learning

**Project:** Intelligent Routing and Decision System
**Repository:** PUSL2099-MLP-Routing-Coursework
**Document Version:** 1.0
**Last Updated:** 30 November 2026
**Document Status:** Pending Final Team Confirmation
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
- Enable parallel implementation through clearly defined responsibilities and shared interfaces.
- Document technical decisions, assumptions and limitations.

All members should follow the agreed contracts. Changes affecting another member must be communicated and approved before implementation.

### 1.1 Relationship with Supporting Documents

This agreement must be read together with:

- [Lecture-Based Technical Review](LECTURE_BASED_TECHNICAL_REVIEW.md)
- [Revised Development Plan](REVISED_DEVELOPMENT_PLAN.md)

The Lecture-Based Technical Review provides theoretical justification for the proposed technical approach and identifies unresolved technical decisions.

This version supersedes the category-based development restrictions in the Revised Development Plan and earlier issue descriptions. Development will follow the shared interfaces, assigned responsibilities and agreed project deadlines.

The Shared Interface Agreement defines the technical contracts that members must follow during authorized development.

Any inconsistency between these documents must be resolved through team review before the affected implementation begins.


### 1.2 Development Authorization

Following team confirmation of this agreement, all members may proceed with parallel implementation on their assigned feature branches.

Members must follow the shared interfaces, coordinate changes affecting other components and test their implementations before integration.

Final experiments must use the integrated and tested system under consistent experimental conditions.

Lecturer clarification is not a prerequisite for development. Any subsequent lecturer instructions must be reviewed and followed where applicable.

This agreement does not replace the official coursework assessment brief or constitute formal lecturer approval.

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
- `LECTURE_BASED_TECHNICAL_REVIEW.md` — Background research and theoretical justification.
- `REVISED_DEVELOPMENT_PLAN.md` — Earlier development planning reference, superseded by this agreement where development restrictions differ.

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

**DataLoader Batch Contract**

Each training, validation and test DataLoader must return exactly two elements:

- `features`: torch.float32 tensor of shape `(B, 400)`
- `targets`: torch.long tensor of shape `(B,)`

The visited-city mask must not be supplied as a separate batch element.

Member 3 must extract the mask from `features[:, 100:200]` and convert it to `torch.bool`.

Member 4 is responsible for constructing DataLoaders that follow this contract.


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
- `two_opt()` must preserve the starting city and return a complete valid route.
- `two_opt()` must accept only strictly distance-improving moves, using a small numerical tolerance, and terminate when no further improving move exists.
- `generate_reference_routes()` generates one reference route for each starting city.
- `split_routes()` returns training, validation and testing routes in that order.
- `generate_training_data()` returns the feature matrix X and target vector y.
- `predict_route()` returns a complete valid route using model prediction scores.

The predictor callable must accept a NumPy float32 vector of shape `(400,)` and return 100 finite raw prediction scores as a NumPy float32 array.

Visited cities must be excluded before selecting the next city.

Equal-score and equal-distance choices should use a consistent lowest-index tie-breaking rule.

Invalid input states, invalid predictor output and insufficient route groups raise `ValueError`.

**Dataset Splitting Contract**

- Split complete reference routes before generating classification samples.
- Group equivalent tours, including rotations and reversals, using a canonical tour representation.
- Keep every route belonging to the same group within one dataset split.
- Use seed 42 by default for reproducible group allocation.
- Target a 70/15/15 train, validation and test split by route count, allowing deviations to preserve group integrity.
- Ensure that all three splits are non-empty.
- Reject invalid routes, invalid split ratios and insufficient distinct tour groups with ValueError.
- Record actual route counts, distinct group counts and sample counts for each split.
- If the supplied routes cannot produce a meaningful split, review the route generation strategy before final training.
- Do not use test data for model or hyperparameter selection.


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
- If valid predicted and reference routes have different starting cities, raise `ValueError`.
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

PyTorch built-in optimizers will be used for all five required optimization algorithms, based on the assessment brief's allowance for implementing or configuring optimizers. See Section 22 for the justification and limitations.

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
- Each DataLoader batch must contain exactly `(features, targets)`.
- The visited-city mask must be extracted using `features[:, 100:200].bool()` after transferring the features to the model's device.
- Training, validation and test evaluation must apply the same visited-city masking rules for loss calculation and classification accuracy.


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

Following team confirmation of this agreement, members may develop their assigned components in parallel on their respective feature branches.

### 13.1 Independent Testing Components

Members may use temporary mock components when actual dependencies are unavailable.

| Member | Temporary Testing Component |
|---|---|
| Member 1 | Mock predictor returning 100 finite scores |
| Member 2 | Mock feature arrays and valid target labels |
| Member 3 | Mock model, loss interface and DataLoaders |
| Member 4 | Mock datasets, training histories and evaluation results |

Mock components must:

- Follow the shared function signatures and data contracts.
- Use valid shapes, data types and routing states.
- Remain within testing or clearly identified development-only locations.
- Be replaced with actual components during integration.

Mock experimental results must never be submitted as actual coursework findings.

### 13.2 Independent Development Rules

All members must:

- Work within their assigned responsibilities and feature branches.
- Follow the shared function signatures and data contracts.
- Use mock dependencies when actual dependencies are unavailable.
- Coordinate before modifying another member's assigned files.
- Develop and execute relevant unit tests.
- Document technical assumptions, limitations and experimental decisions.
- Maintain the required AI Tool Use Log.
- Follow Section 23 when changing shared interfaces.
- Submit changes through reviewed pull requests.

### 13.3 Dependency Management and Integration

Members should not unnecessarily wait for other members to complete their implementations.

Actual component compatibility must be verified through cross-member interface tests during integration.

Final experiments must use the integrated and tested system with actual data and components.

All development must remain consistent with the official coursework assessment brief and applicable lecturer instructions.

Team decisions must not be represented as formal lecturer approval.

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


## 15. Development and Integration Sequence

All members must work in parallel wherever dependencies permit.

### 15.1 Project Milestones

| Milestone | Target Date |
|---|---|
| Shared agreement finalization and team confirmation | 30 November 2026 |
| Implementation, integration and testing | 5 December 2026 |
| Final experiments and result generation | 7 December 2026 |
| Report completion | 9 December 2026 |
| Internal submission package completion | 11 December 2026 |
| Official coursework submission deadline | 14 December 2026 |

### 15.2 Development and Integration Order

1. Confirm the Shared Interface Agreement and synchronize feature branches.
2. Establish the shared configuration and required dependencies.
3. Develop and test assigned components in parallel.
4. Integrate data preprocessing, routing and MLP components.
5. Integrate optimizer and training components.
6. Integrate benchmarking, evaluation and visualization components.
7. Execute cross-member interface tests and resolve integration errors.
8. Perform an end-to-end smoke test.
9. Conduct final experiments using all five optimizers.
10. Complete the report and verify the submission package.

The integration order does not restrict independent development.

### 15.3 Smoke Testing

Before final experiments, execute a small end-to-end experiment using:

- All five required optimizers.
- Two training epochs.
- Batch size 32.
- The agreed model architecture.
- Random seed 42.
- A valid reduced dataset.

Smoke-test results must be stored separately from final experimental results.

Resolve integration errors before conducting final experiments.

### 15.4 Final Experiments and Submission

Final experiments must follow the configuration and fair comparison requirements defined in Sections 8, 9 and 10.

All members must document their implementations, mathematical explanations, complexity analysis and relevant AI Tool Use Logs throughout development.

The final submission must satisfy the official assessment brief and contain actual experimental results.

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



## 18. Git and GitHub Collaboration

### 18.1 Assigned Feature Branches

| Member | Feature Branch |
|---|---|
| Member 1 | `feature/data-routing` |
| Member 2 | `feature/mlp-model` |
| Member 3 | `feature/optimizers` |
| Member 4 | `feature/benchmarking` |

Each member is responsible for developing and testing their assigned components.

### 18.2 Development Workflow

1. Synchronize the assigned feature branch with the latest main branch.
2. Update the related GitHub Issue status to In Progress.
3. Implement and test the assigned functionality.
4. Commit changes using meaningful commit messages.
5. Push changes to the assigned feature branch.
6. Create a pull request linked to the relevant GitHub Issue.
7. Request a review from at least one other team member.
8. Address review feedback and resolve merge conflicts.
9. Merge reviewed and tested changes into main.
10. Synchronize feature branches with the updated main branch.

### 18.3 GitHub Issue Management

Use the existing GitHub Project board to track progress:

- Backlog: Work not yet ready to begin.
- Ready: Work ready for implementation.
- In Progress: Implementation or testing in progress.
- In Review: Work submitted for review.
- Done: Assigned work completed, tested, reviewed and integrated.

An issue must not be closed until its required tasks and acceptance criteria have been satisfied.

### 18.4 Pull Request Requirements

Before merging, verify that:

- Changes follow the shared interfaces and assigned responsibilities.
- Relevant tests have been executed successfully.
- Changes do not introduce unnecessary or unrelated modifications.
- Required documentation and AI Tool Use Logs are maintained.
- At least one other team member has reviewed the changes.
- Review feedback and merge conflicts have been resolved.

### 18.5 Collaboration Rules

- Do not commit implementation changes directly to main.
- Do not modify another member's assigned files without coordination.
- Coordinate shared interface changes according to Section 23.
- Do not commit virtual environments, temporary files, credentials or secrets.
- Avoid force-pushing shared branches.
- Do not present mock results as actual experimental findings.
- Do not claim lecturer approval that has not been received.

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

## 22. Technical Decisions and Justifications

**Decision Date:** 30 November 2026
**Lecturer Clarification:** Not received
**Decision Status:** Selected for implementation, pending team confirmation

### 22.1 Selected Technical Decisions

| Technical Decision | Selected Approach | Justification |
|---|---|---|
| MLP problem formulation | Next-unvisited-city classification | Supports MLP classification and sequential construction of complete routes. |
| Reference route generation | Nearest Neighbor and 2-opt | Provides practical heuristic routes and supervised training labels. |
| Dataset generation | Multiple starting cities using the supplied distance matrix | The assessment brief permits the group to decide whether synthetic data generation is necessary. |
| Optimizer implementation | PyTorch built-in optimizers | The assessment brief permits implementing or configuring the five required optimizers. |

### 22.2 Implementation Conditions

- Retain the agreed 400-feature input and 100-class output.
- Apply visited-city masking consistently during training, evaluation and route prediction.
- Generate complete routes that visit every city exactly once before returning to the starting city.
- Group equivalent tours before splitting the dataset.
- Verify dataset split feasibility before final training.
- Introduce additional data generation only if necessary.
- Compare all five optimizers under identical epoch counts, batch sizes, initial model parameters and training batch ordering.
- Document the mathematical formulation, optimizer update rules and computational complexity.
- Maintain original implementation work, appropriate references and the required AI Tool Use Log.

### 22.3 Assumptions and Limitations

- Next-city prediction is the team's interpretation of the routing classification task.
- Heuristic reference routes are not guaranteed to be globally optimal.
- Classification accuracy alone does not establish route quality.
- Evaluation using one distance matrix does not demonstrate generalization to unseen matrices.
- Grouping equivalent tours reduces identical-tour leakage but does not guarantee that all routing states are independent.
- PyTorch optimizer usage is based on the assessment wording, not explicit lecturer approval.

### 22.4 Implementation Authorization

The selected technical decisions are based on the assessment brief, relevant lecture materials and technical justification.

Once the essential shared interfaces are finalized and agreed by the team, members may proceed with parallel implementation on their assigned branches.

The absence of lecturer clarification will not independently prevent development.

Any subsequent lecturer instructions must be reviewed and followed where applicable.

These decisions must not be represented as formally approved by the lecturer.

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



## 24. Team Confirmation

All four members must review the Shared Interface Agreement and confirm their understanding of:

- Assigned responsibilities.
- Shared function signatures and data contracts.
- Technical decisions and limitations.
- Experimental comparison requirements.
- Project deadlines.

Team confirmation must be recorded through the existing GitHub pull request.

Once the agreement is confirmed and merged into main, members may synchronize their feature branches and begin parallel implementation.

Any subsequent changes affecting shared interfaces must follow Section 23.

Team confirmation establishes the agreed development baseline. It does not constitute formal lecturer approval or override the official coursework assessment brief.

---


## 25. Version History

| Version | Description | Status |
|---|---|---|
| 0.1 | Initial consolidated Shared Interface Agreement | Superseded |
| 0.2 | Revised technical review and development planning | Superseded |
| 1.0 | Finalized technical decisions, clarified shared interfaces and simplified development workflow | Pending Final Team Confirmation |

### 25.1 Version 1.0 Changes

- Documented the four selected technical decisions and their justifications.
- Clarified the DataLoader batch structure.
- Finalized dataset splitting and leakage prevention requirements.
- Clarified routing and route evaluation contracts.
- Retained controlled experimental comparison requirements.
- Removed category-based development restrictions.
- Established parallel implementation and integration procedures.
- Included agreed project deadlines.
- Simplified team confirmation and GitHub collaboration requirements.

Version 1.0 supersedes earlier development restrictions.

Subsequent changes must follow the change management requirements defined in Section 23.

---
**End of Shared Interface Agreement — Version 0.2**