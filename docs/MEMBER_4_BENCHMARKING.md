# Member 4 Benchmarking, Evaluation and Visualization

This note records the Member 4 benchmark method, the saved experiment results, and the limits of the current evaluation. The result values below come from the committed CSV and configuration files in `results/`.

## Shared interfaces used

The benchmark reuses the project interfaces instead of reimplementing other members' components:

- `src.optimizers.create_optimizer` creates each optimizer.
- `src.trainer.train_model` trains each fresh model, and `evaluate_model` evaluates the held-out test split.
- `src.mlp_model.predict_scores` supplies model scores to `src.routing.predict_route`.
- `src.route_utils.evaluate_route` validates a predicted tour and compares it with the held-out reference tour.
- `src.main.run_pipeline` prepares the configured splits, runs the benchmark, saves the results, and generates the figures.

The Member 4 DataLoader contract is `(features, targets)`, where features have shape `(B, 400)` and type `torch.float32`, and targets have shape `(B,)` and type `torch.long`. No shared function signature or other member's source file was changed for this work.

No shared interface changes are proposed. The only additional provenance fields are contained in the Member 4 experiment configuration: `git_commit_id` and `git_worktree_dirty`.

## Experimental method

The saved run uses the 100-city distance matrix and route-grouped split recorded in `experiment_config.json`:

| Split | Routes | Distinct route groups | Samples |
|---|---:|---:|---:|
| Training | 70 | 61 | 6,930 |
| Validation | 15 | 15 | 1,485 |
| Test | 15 | 15 | 1,485 |

The model has a 400-128-64-100 architecture, ReLU activations, masked cross-entropy, 100 epochs, batch size 32, seed 42, and CPU execution. Each optimizer starts from a fresh model restored to the same cloned initial weights. The training DataLoader generator is reset to reproduce the same sample order. Each optimizer gets a new optimizer instance. The reported timing uses `time.perf_counter` for training only; validation time is excluded.

The saved baseline learning rates are SGD 0.01, SGD with Momentum 0.01, Adam 0.001, RMSprop 0.001, and AdaGrad 0.01. These are configured baselines, not the result of a recorded equal-budget tuning study. The held-out test split is used for final evaluation, not for selecting these learning rates. Early stopping and learning-rate scheduling are recorded as disabled.

Classification metrics are calculated with the shared visited-city masking rules. Route quality is measured separately by predicting tours for the same 15 test starting cities, calculating distance with the original matrix, and comparing each valid tour with its nearest-neighbour/2-opt reference. Relative gap is `(predicted distance - reference distance) / reference distance * 100`. The heuristic reference is not a proven global optimum.

## Recorded comparison

| Optimizer | Test accuracy | Test loss | Total training (s) | Mean epoch (s) | Valid routes | Mean route distance | Mean relative gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| SGD | 81.95% | 0.5716 | 24.94 | 0.2494 | 15/15 | 948.38 | +11.54% |
| SGD + Momentum | 85.25% | 0.8162 | 26.89 | 0.2689 | 15/15 | 874.25 | +2.83% |
| Adam | 85.59% | 0.8950 | 37.29 | 0.3729 | 15/15 | 929.78 | +9.37% |
| RMSprop | 84.92% | 0.8879 | 33.00 | 0.3300 | 15/15 | 931.76 | +9.62% |
| AdaGrad | 86.60% | 0.4092 | 29.43 | 0.2943 | 15/15 | 901.07 | +6.00% |

The metric leaders differ: AdaGrad has the highest test accuracy and lowest test loss; SGD with Momentum has the lowest mean route distance and relative gap; plain SGD has the shortest recorded training time. All five optimizers produced valid routes for all 15 test starts. The saved run therefore does not support one optimizer as best on every measure.

### Convergence, generalization and per-optimizer findings

The following values are the final epoch records in `training_history.csv`. The threshold columns show the first epoch whose validation accuracy reached the stated level; “not reached” means no saved epoch reached that threshold.

| Optimizer | Final train accuracy | Final validation accuracy | Final train loss | Final validation loss | First validation accuracy ≥80% | First validation accuracy ≥85% | Final train–validation accuracy gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| SGD | 87.99% | 81.41% | 0.4094 | 0.5749 | 85 | Not reached | 6.58 pp |
| SGD + Momentum | 99.97% | 83.97% | 0.0070 | 0.8646 | 15 | 51 | 16.00 pp |
| Adam | 99.57% | 85.45% | 0.0193 | 0.9163 | 6 | 16 | 14.11 pp |
| RMSprop | 99.57% | 86.33% | 0.0154 | 0.8171 | 8 | 17 | 13.24 pp |
| AdaGrad | 92.70% | 86.26% | 0.2439 | 0.4099 | 12 | 25 | 6.44 pp |

Adam crossed the 80% and 85% validation thresholds earliest, while RMSprop ended with the highest validation accuracy. Those validation results do not select the test winner: AdaGrad had the highest held-out test accuracy (86.60%) and lowest test loss (0.4092). SGD with Momentum learned the training set almost perfectly, but its 16.00 percentage-point final training-to-validation gap and 0.8646 validation loss indicate a generalization concern in this run. Adam and RMSprop also ended with substantially higher training than validation accuracy. AdaGrad and plain SGD had smaller accuracy gaps, though SGD converged more slowly and had the weakest test and route metrics. These are signs observed on one split, not a statistical overfitting test.

The differences are compatible with the optimizers' update rules, but one run cannot establish the cause. Plain SGD applies a fixed learning rate and descended gradually here. Momentum adds a velocity term and produced the best mean routes while fitting the training routes very closely. Adam combines first- and second-moment estimates, and RMSprop scales updates using a running squared-gradient average; both reached 85% validation accuracy early, while their small training losses and higher test losses show that faster training fit did not guarantee better held-out performance. AdaGrad accumulates squared gradients, reducing effective step sizes over time; it retained a smaller train–validation gap and led on test loss and accuracy. The training-loss graph shows occasional late increases in Adam's curve; RMSprop and Momentum also have small fluctuations, while SGD changes more smoothly but much more slowly. These observations do not replace repeated-seed stability analysis.

Optimizer-specific trade-offs under this configuration:

- **SGD:** Fastest recorded training (24.94 seconds) and a relatively small final train–validation gap, but it took 85 epochs to reach 80% validation accuracy, never reached 85%, and had the lowest test accuracy (81.95%) and highest mean route distance (948.38).
- **SGD with Momentum:** Best routing result, with 874.25 mean distance and a +2.83% mean gap. It trained in 26.89 seconds, but its very low training loss alongside higher validation and test losses suggests a pronounced generalization gap.
- **Adam:** Reached 85% validation accuracy fastest (epoch 16), but had the slowest measured training time (37.29 seconds), highest test loss (0.8950), and a +9.37% mean route gap. Its early validation progress did not translate into the best final test result.
- **RMSprop:** Highest final validation accuracy (86.33%) and reached 85% at epoch 17. Its test accuracy was 84.92%; its route distance (931.76) and +9.62% relative gap were weaker than Momentum and AdaGrad in this run.
- **AdaGrad:** Best test accuracy (86.60%) and test loss (0.4092), with the second-lowest training time (29.43 seconds) and a small train–validation accuracy gap. Its route quality was intermediate: 901.07 mean distance and +6.00% mean gap.

The shared reference routes averaged 850.54 distance units across the 15 held-out starts. The route-distance graph includes that mean as a labelled horizontal reference line. SGD with Momentum was closest to the heuristic references (23.71 mean absolute gap units); the references are nearest-neighbour/2-opt solutions, so this does not establish distance from a global optimum. All optimizers returned 15/15 valid tours. In this test set, the model with the best next-city accuracy was not the model with the best route distance. A route is a sequence of dependent decisions: a locally correct next-city prediction does not ensure the shortest complete tour.

### Measured time and theoretical complexity

The MLP has 66,084 trainable parameters. With parameter count denoted by \(P\), each optimizer's parameter update is \(O(P)\), while dense forward/backward work over an epoch scales with the number of training samples and the network operations. The five optimizer updates share the same asymptotic parameter-wise order; measured CPU times differ because their arithmetic, state updates, tensor operations and runtime overhead differ. Training time alone is not evidence for a different Big-O order.

Approximate extra optimizer-state storage for this model, using one 32-bit value per parameter, is 0 for plain SGD without momentum, about 258 KiB for Momentum, RMSprop or AdaGrad, and about 516 KiB for Adam's two moment buffers. These are state-buffer estimates only: they exclude model parameters, gradients, framework allocation overhead and other runtime memory. The experiment did not directly measure peak memory.

Route generation is performed after training and is excluded from the reported training time. With 15 test starts and 99 next-city choices per complete 100-city tour, each optimizer performs up to 1,485 model-scoring steps for route construction, plus route validation and distance evaluation. This additional inference work is common across optimizers; the route quality differences arise from their trained weights and the greedy decoding process.

### Saved figures

The actual figures are saved under `results/figures/`: validation accuracy, training loss, training time, test accuracy, route distance, and route validity. All six are regenerated from the saved CSV files, use the same optimizer display names and colors, show units or metric scale in their axis labels, and include all five optimizers. Accuracy and route validity are converted from the saved 0–1 fractions to percentages for display. The route-distance figure also shows the mean valid reference distance calculated from `route_evaluation.csv`. If all values for an optimizer are missing in a line plot, its legend marks the series as unavailable.

### Reproducibility and recorded environment

The run uses Python random, NumPy and PyTorch seed 42, identical cloned initial model weights, the same seeded training sample order, fixed route-grouped train/validation/test splits, and a fresh model and optimizer for each run. Validation and test loading are not shuffled. The saved environment is Python 3.12.10, PyTorch 2.15.0+cpu, NumPy 2.5.5 and Pandas 3.1.2, on Windows 11 with an AMD64 Family 25 Model 97 processor. Timing uses `time.perf_counter` around training batches only; per-epoch validation and the later test and route evaluation are excluded. Matplotlib is used to create the figures.

The evaluated implementation and result artifacts are contained in Git commit `3f294d29baa91f4f724e32987a2a4a74893aa087`. That identifier has been added to the saved experiment configuration by checking the commit that contains the evaluated sources and results. The original run did not record whether the worktree was clean, so `git_worktree_dirty` is recorded as unknown (`null`). New benchmark runs now record both the current commit and whether the worktree has uncommitted changes.

### Saved artifact sizes

The three CSV files total 61,326 bytes, the JSON configuration is 3,288 bytes, and the six figures total 393,348 bytes. Together, the saved benchmark artifacts occupy 457,962 bytes (about 447.2 KiB). These figures describe the current local outputs, not the virtual environment or package cache.

## Tests and failure handling

The Member 4 tests cover the loader contract, deterministic training order, the five-optimizer benchmark path, agreed result schemas, result exports, visualization outputs, and missing input validation. The mock benchmark tests check a fresh model and optimizer per run, equal starting weights, epochs, batch sizes and ordering, the held-out test split, route distance and gap aggregation for positive and negative gaps, invalid routes, individual route-prediction failures, and continued runs after a simulated optimizer failure. The evaluation test verifies that shared test evaluation restores the model mode without changing parameters. Export tests reload every CSV and the JSON configuration, check their columns, types and row values, and exercise missing-Git provenance handling. Visualization tests check percentage conversion, consistent labels and colors, unavailable metric labels, and the reference-distance line calculated from valid route records. Mock values are used only in tests and are not written to the actual result CSVs.

Verification on 14 December 2026 with the project `.venv312` environment (Python 3.12.10): **100 tests passed in 15.37 seconds**.

Global invalid inputs are rejected before experiments. A failed optimizer is recorded in the summary and experiment configuration; an individual route failure is recorded separately while other route evaluations continue. Unavailable metrics remain missing rather than being replaced by zero.

## Limitations and pending project decisions

- Results use one distance matrix and one random seed, so they do not demonstrate generalization to unseen matrices or statistical significance.
- Optimizer-specific learning rates were used as configured baseline values; no equal-budget learning-rate tuning or repeated-seed comparison was performed.
- The 15 held-out starts come from heuristic reference routes; those routes may not be globally optimal.
- Classification accuracy measures next-city prediction and does not by itself establish whole-route quality.
- Training times describe this recorded CPU/software environment and should not be treated as hardware-independent.
- GitHub Issue #4 remains a draft and records development authorization as pending. The shared agreement also states that formal lecturer approval has not been received. This note records the implementation and experiment evidence without representing either approval as granted.
- The separate English Member 4 AI-use PDF is an activity summary. A full transcript supplement preserves 48 turns from the accessible referenced conversation in its original language; uploaded attachment contents and a separate Work-chat transcript were unavailable. Include any additional AI conversations if the coursework requires them.
