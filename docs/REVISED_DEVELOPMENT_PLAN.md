
# Revised Development Plan

## PUSL2099 — Algorithms for Machine Learning
### Intelligent Routing & Decision System

| Document Information | Details |
|---|---|
| Version | 0.1 |
| Date | 28 November 2026 |
| Prepared by | Member 1 |
| Status | Provisional — Pending Team Approval |
| Team Size | 4 Members |
| Related Pull Request | PR #5 |
| Lecturer Confirmation | Pending |

---

## 1. Purpose

This document defines a revised development strategy that
allows the team to undertake selected low-risk implementation
activities without unnecessarily waiting for lecturer clarification.

The objectives are to:

- Reduce unnecessary development delays.
- Enable independent development by all four members.
- Minimize dependencies between team members.
- Reduce potential implementation rework.
- Maintain consistent technical interfaces.
- Preserve academic integrity.
- Ensure fair experimental comparison.
- Keep unresolved technical decisions provisional.

This plan does not represent formal lecturer approval.

---

## 2. Related Documents

This development plan should be read together with:

- [Shared Interface Agreement](SHARED_INTERFACE_AGREEMENT.md)
- [Lecture-Based Technical Review](LECTURE_BASED_TECHNICAL_REVIEW.md)
- PUSL2099 Coursework Guidelines (Provisional)
- Assigned GitHub Issues #1–#4

The Shared Interface Agreement defines technical contracts.

The Lecture-Based Technical Review provides theoretical
justification and identifies unresolved technical decisions.

This document defines development priorities, implementation
permissions and coordination procedures.

Any inconsistency between these documents must be resolved
through team review before implementation begins.

---

## 3. Team Responsibilities

| Member | Assigned Responsibility | Feature Branch | Issue |
|---|---|---|---|
| Member 1 | Data Preprocessing and Routing | feature/data-routing | #1 |
| Member 2 — Tharani | MLP Architecture and Loss Function | feature/mlp-model | #2 |
| Member 3 — Jayen | Optimizers and Model Training | feature/optimizers | #3 |
| Member 4 — Nadun | Benchmarking, Evaluation and Visualization | feature/benchmarking | #4 |

Each member is responsible for implementing, testing,
documenting and explaining their assigned components.

Members should not be required to complete another
member's assigned implementation.

---

## 4. Implementation Categories

### Category A — Low-Risk Implementation

Activities that are supported by the coursework requirements,
lecture concepts or general software development requirements.

These activities may begin after team agreement on the
revised development plan.

### Category B — Experimental Implementation

Activities involving provisional technical decisions.

These activities may be developed as modular prototypes
after team agreement.

They must remain replaceable and must not be treated
as finalized design decisions.

### Category C — Deferred Implementation

Activities requiring finalized technical decisions,
completed dependencies or actual system integration.

These activities must remain deferred until the relevant
technical and integration requirements are satisfied.

---

## 5. Member 1 — Data Preprocessing and Routing

Branch: `feature/data-routing`

Related issue: #1

### 5.1 Category A — Low-Risk Tasks

- [ ] Implement CSV distance matrix loading.
- [ ] Implement distance matrix validation.
- [ ] Implement distance normalization.
- [ ] Implement Nearest Neighbor routing.
- [ ] Implement route validity checking.
- [ ] Implement total route distance calculation.
- [ ] Develop independent unit tests.

### 5.2 Category B — Experimental Tasks

- [ ] Implement experimental 2-opt route improvement.
- [ ] Generate reference routes.
- [ ] Implement the proposed 400-feature state encoding.
- [ ] Generate next-city classification labels.
- [ ] Experiment with training, validation and testing splits.
- [ ] Implement route prediction using a mock predictor.
- [ ] Investigate equivalent tours and potential data leakage.

### 5.3 Category C — Deferred Tasks

- [ ] Finalize the training dataset strategy.
- [ ] Integrate the actual trained MLP.
- [ ] Conduct final route prediction experiments.
- [ ] Conduct final route-quality evaluation.

### 5.4 Assigned Source Files

- `src/data_loader.py`
- `src/preprocessing.py`
- `src/routing.py`
- `src/route_utils.py`

### 5.5 Proposed Implementation Order

1. CSV loading
2. Distance matrix validation
3. Distance normalization
4. Route validity and distance calculation
5. Nearest Neighbor implementation
6. Independent unit testing
7. Experimental routing and dataset generation

### 5.6 Independent Development Strategy

Member 1 can develop routing and preprocessing functions
using the supplied distance matrix.

A mock predictor can be used to test the proposed
route prediction interface without requiring Member 2's
actual trained model.

---

## 6. Member 2 — MLP Architecture and Loss Function

Assigned member: Tharani

Branch: `feature/mlp-model`

Related issue: #2

### 6.1 Category A — Low-Risk Tasks

- [ ] Implement a configurable MLP architecture.
- [ ] Implement input, hidden and output layers.
- [ ] Implement ReLU activation.
- [ ] Implement forward propagation.
- [ ] Test network input and output dimensions.
- [ ] Develop independent mock-data tests.
- [ ] Document mathematical formulation and complexity.

### 6.2 Category B — Experimental Tasks

- [ ] Test the proposed 400-128-64-100 architecture.
- [ ] Implement multiclass Cross-Entropy loss.
- [ ] Implement visited-city masking.
- [ ] Experiment with next-city classification.
- [ ] Implement the proposed predict_scores interface.
- [ ] Test masked loss and gradient behavior.

### 6.3 Category C — Deferred Tasks

- [ ] Finalize the MLP architecture.
- [ ] Integrate Member 1's actual routing dataset.
- [ ] Finalize the loss function.
- [ ] Conduct full model integration and performance validation.

### 6.4 Assigned Source Files

- `src/mlp_model.py`
- `src/loss.py`

### 6.5 Proposed Implementation Order

1. Configurable MLP architecture
2. Hidden layers and activation functions
3. Forward propagation
4. Mock input and output testing
5. Experimental loss and masking
6. Independent unit testing

### 6.6 Independent Development Strategy

Member 2 can use mock feature vectors, target labels
and visited-city masks.

Proposed mock batch dimensions:

| Component | Shape |
|---|---|
| Input features | (32, 400) |
| Target labels | (32,) |
| Visited-city mask | (32, 100) |
| Model output | (32, 100) |

Mock targets must represent unvisited cities.

The visited-city mask must remain consistent with
the encoded input features.

The proposed dimensions remain provisional.

---

## 7. Member 3 — Optimizers and Model Training

Assigned member: Jayen

Branch: `feature/optimizers`

Related issue: #3

### 7.1 Category A — Low-Risk Tasks

- [ ] Implement a modular optimizer factory.
- [ ] Configure the five required optimizers.
- [ ] Implement a reusable training loop.
- [ ] Implement a generic model evaluation framework.
- [ ] Implement training execution time measurement.
- [ ] Develop independent mock-model and dataset tests.
- [ ] Document optimizer equations and complexity.

### 7.2 Category B — Experimental Tasks

- [ ] Conduct learning-rate experiments.
- [ ] Experiment with optimizer-specific parameters.
- [ ] Implement masked classification accuracy.
- [ ] Test experimental loss function integration.
- [ ] Conduct mock-data convergence experiments.
- [ ] Test reproducibility and random-seed behavior.

### 7.3 Category C — Deferred Tasks

- [ ] Finalize optimizer hyperparameters.
- [ ] Train using the actual routing dataset and MLP.
- [ ] Conduct final training runs for all five optimizers.
- [ ] Conduct final trained-model performance validation.

### 7.4 Assigned Source Files

- `src/optimizers.py`
- `src/trainer.py`

### 7.5 Required Optimizers

| Optimizer | Proposed Implementation | Initial Learning Rate |
|---|---|---|
| SGD | torch.optim.SGD | 0.01 |
| SGD with Momentum | torch.optim.SGD with momentum | 0.01 |
| Adam | torch.optim.Adam | 0.001 |
| RMSprop | torch.optim.RMSprop | 0.001 |
| AdaGrad | torch.optim.Adagrad | 0.01 |

The learning rates are provisional starting values.

PyTorch optimizer configuration is proposed based on
the coursework wording "implement or configure".

Explicit lecturer confirmation regarding PyTorch
built-in optimizers remains pending.

Optimizer implementations must remain replaceable.

### 7.6 Proposed Implementation Order

1. Modular optimizer factory
2. Configuration of five optimizers
3. Independent mock model and dataset
4. Generic training and evaluation loops
5. Execution time measurement
6. Fair comparison testing
7. Independent unit testing

### 7.7 Independent Development Strategy

Member 3 can develop and test the training framework
using an independent mock model, mock loss function
and mock dataset.

The actual routing dataset and MLP are required only
for subsequent integration and final experiments.

---

## 8. Member 4 — Benchmarking, Evaluation and Visualization

Assigned member: Nadun

Branch: `feature/benchmarking`

Related issue: #4

### 8.1 Category A — Low-Risk Tasks

- [ ] Develop a modular benchmarking framework.
- [ ] Implement CSV result-saving functions.
- [ ] Implement accuracy comparison visualizations.
- [ ] Implement loss convergence visualizations.
- [ ] Implement execution time comparison visualizations.
- [ ] Develop independent mock-result tests.
- [ ] Document the experimental evaluation methodology.

### 8.2 Category B — Experimental Tasks

- [ ] Implement route distance comparison.
- [ ] Implement route validity comparison.
- [ ] Implement relative reference-gap analysis.
- [ ] Experiment with DataLoader preparation.
- [ ] Conduct mock-based end-to-end benchmarking.
- [ ] Implement and test failed experiment handling.

### 8.3 Category C — Deferred Tasks

- [ ] Complete actual system integration.
- [ ] Conduct final benchmarking of all five optimizers.
- [ ] Conduct final test dataset evaluation.
- [ ] Generate final experimental graphs and tables.
- [ ] Interpret actual experimental results.

### 8.4 Assigned Source Files

- `src/benchmark.py`
- `src/visualization.py`
- `src/main.py`

### 8.5 Evaluation Metrics

| Metric | Purpose |
|---|---|
| Classification accuracy | Prediction correctness |
| Training loss | Learning progress |
| Validation loss | Validation performance |
| Execution time per epoch | Computational efficiency |
| Route validity rate | Routing correctness |
| Total route distance | Route quality |
| Relative reference gap | Comparison with reference routes |

Relative reference gap must not be described as a
global optimality gap.

### 8.6 Proposed Result Files

- `results/training_history.csv`
- `results/benchmark_summary.csv`
- `results/route_evaluation.csv`
- `results/experiment_config.json`

### 8.7 Proposed Visualization Files

- `results/figures/accuracy_comparison.png`
- `results/figures/loss_comparison.png`
- `results/figures/execution_time_comparison.png`
- `results/figures/test_accuracy_comparison.png`
- `results/figures/route_distance_comparison.png`
- `results/figures/route_validity_comparison.png`

### 8.8 Proposed Implementation Order

1. Define benchmark result structures.
2. Generate independent mock experimental results.
3. Implement CSV result-saving functions.
4. Implement visualization functions.
5. Test metrics and error handling.
6. Develop independent unit tests.
7. Complete actual system integration when permitted.

### 8.9 Independent Development Strategy

Member 4 can develop benchmarking and visualization
functions using mock training histories, evaluation
metrics and routing results.

Mock results must never be presented as actual
coursework experimental results.

---

## 9. Development Phases

### Phase 0 — Planning and Team Agreement

- [x] Prepare the initial Shared Interface Agreement.
- [x] Prepare the Lecture-Based Technical Review.
- [x] Identify proposed implementation categories.
- [ ] Complete the Revised Development Plan.
- [ ] Complete independent team reviews.
- [ ] Resolve outstanding technical concerns.
- [ ] Update the Shared Interface Agreement.
- [ ] Update GitHub Issues #1–#4.
- [ ] Obtain team agreement.
- [ ] Establish the approved shared development baseline.

### Phase 1 — Independent Low-Risk Implementation

All four members may work in parallel after the
Phase 0 requirements have been satisfied.

Activities include:

- Category A implementation
- Shared configuration and dependency setup
- Independent mock-based testing
- Unit testing
- Technical documentation
- AI Tool Use Log maintenance

### Phase 2 — Experimental Implementation

Activities include:

- Category B prototypes
- Experimental routing strategies
- Experimental dataset generation
- Experimental classification formulation
- Loss and masking experiments
- Optimizer configuration experiments
- Mock-based benchmarking

All experimental decisions must remain provisional.

### Phase 3 — Design Review and Integration Preparation

Activities include:

- Review experimental findings.
- Review dataset split feasibility.
- Review lecturer feedback if available.
- Resolve outstanding technical decisions.
- Finalize the necessary shared interfaces.
- Confirm compatibility between modules.
- Review implementation and unit-test results.

Unresolved decisions must be documented.

If lecturer clarification remains unavailable,
the team must explicitly assess the academic risks
before authorizing any affected final implementation.

### Phase 4 — System Integration

Activities include:

- Integrate approved preprocessing and routing components.
- Integrate the MLP architecture and loss function.
- Integrate optimizer and training components.
- Integrate benchmarking and visualization components.
- Execute cross-member interface tests.
- Execute end-to-end integration tests.
- Conduct a reduced smoke-test experiment.

### Phase 5 — Final Experiments

Activities include:

- Finalize the experimental configuration.
- Train all five optimizers under controlled conditions.
- Evaluate classification performance.
- Evaluate route validity and route quality.
- Record execution times.
- Generate actual result files.
- Generate final comparison graphs.

Final experiments must not begin until the necessary
design and integration reviews have been completed.

### Phase 6 — Report and Submission

Activities include:

- Problem formulation
- Algorithm justification
- Mathematical formulation
- Computational complexity analysis
- Experimental methodology
- Results and discussion
- Limitations
- Source code documentation
- Required screenshots
- AI Tool Use Log
- Final submission verification

---

## 10. Independent Development and Dependencies

| Member | Independent Development Inputs | Final Integration Dependencies |
|---|---|---|
| Member 1 | Supplied matrix and mock predictor | Trained MLP |
| Member 2 | Mock features, labels and masks | Actual routing dataset |
| Member 3 | Mock model, loss and dataset | Actual MLP and routing dataset |
| Member 4 | Mock histories and evaluation results | Completed routing, MLP and training modules |

All members must follow the agreed technical contracts.

Temporary mock implementations must not overwrite
another member's assigned source files.

Mocks should be maintained in test files or
clearly identified development-only locations.

---

## 11. Shared Configuration

The shared configuration should remain centralized
in `src/config.py`.

Member 1 is responsible for maintaining the shared
configuration with input from the other members.

Proposed experimental settings:

| Setting | Proposed Value |
|---|---|
| Number of cities | 100 |
| Input features | 400 |
| Hidden layers | 128, 64 |
| Output classes | 100 |
| Activation | ReLU |
| Loss function | Multiclass Cross-Entropy |
| Training ratio | 70% |
| Validation ratio | 15% |
| Testing ratio | 15% |
| Epochs | 100 |
| Batch size | 32 |
| Random seed | 42 |
| Device | CPU |
| Early stopping | Disabled |
| Timing unit | Seconds |

These values are provisional.

The dataset ratios are target ratios and may require
adjustment to preserve equivalent-tour grouping.

The detailed configuration contract remains defined
in the Shared Interface Agreement.

Development tests may use smaller datasets and
fewer epochs.

---

## 12. Fair Experimental Comparison

The final optimizer comparison must maintain:

- Identical initial model weights and biases.
- Identical model architecture.
- Identical dataset splits.
- Identical batch sizes.
- Identical epoch counts.
- Identical batch ordering.
- Identical loss formulation.
- Consistent random-seed controls.
- Consistent hardware and execution environment.
- Consistent execution time measurement.
- Fresh optimizer state for each experiment.

Optimizer-specific hyperparameters may differ where
technically justified.

Any hyperparameter tuning must use a comparable
experimental budget and validation-based selection.

The test dataset must not be used for tuning.

---

## 13. Testing Strategy

### 13.1 Independent Unit Testing

Each member must test their assigned components
before requesting integration.

Tests should cover:

- Expected input and output behavior
- Invalid input handling
- Shape and data-type requirements
- Numerical correctness
- Relevant edge cases
- Reproducibility where applicable

### 13.2 Mock-Based Testing

Mock components may be used to remove dependencies
during independent development.

Mocks must follow the agreed interface contracts.

Mock data and results must remain separate from
actual experimental results.

### 13.3 Cross-Member Interface Testing

The team must verify compatibility between:

- Routing data and MLP inputs
- MLP outputs and loss functions
- Loss functions and training loops
- Training histories and benchmarking
- Model prediction interfaces and routing
- Route evaluation and result-saving functions

### 13.4 Integration Testing

After the required modules are available:

- Execute the complete unit-test suite.
- Execute cross-member interface tests.
- Execute end-to-end integration tests.
- Conduct a reduced smoke-test experiment.
- Resolve identified errors before final experiments.

### 13.5 Smoke-Test Configuration

Proposed smoke-test settings:

- All five optimizers
- 2 epochs
- Batch size of 32
- Random seed of 42
- A valid reduced dataset subset
- The same approved model architecture
- Separate development result files

Smoke-test results must not replace final results.

---

## 14. GitHub Collaboration Workflow

### 14.1 Branch Management

Each member must work on their assigned feature branch.

Direct implementation changes to the main branch
should be avoided.

Shared documentation changes must be coordinated
through the documentation branch and pull requests.

### 14.2 Shared Development Baseline

Before implementation begins:

- Complete the necessary team reviews.
- Resolve relevant PR #5 feedback.
- Update the Shared Interface Agreement.
- Obtain team agreement on the revised plan.
- Merge the reviewed documentation PR.
- Synchronize individual feature branches with main.

The existing PR #5 must not be merged prematurely.

### 14.3 Development Workflow

Each member should:

1. Confirm the assigned task and implementation category.
2. Synchronize the assigned feature branch.
3. Implement the relevant component.
4. Execute independent tests.
5. Document technical decisions.
6. Record relevant AI tool usage.
7. Commit changes with descriptive messages.
8. Push changes to the assigned branch.
9. Open a pull request when the component is ready.
10. Address review feedback before merging.

### 14.4 Pull Request Requirements

Each implementation pull request should include:

- Related GitHub issue
- Summary of implemented functionality
- Implementation category
- Files changed
- Tests executed
- Test results
- Known limitations
- Provisional decisions, if applicable

At least one other team member should review
the implementation before merging.

### 14.5 Project Board Status

| Status | Meaning |
|---|---|
| Backlog | Task is awaiting preparation or authorization |
| Ready | Task is approved and ready to begin |
| In progress | Assigned member is actively implementing |
| In review | Implementation is submitted for review |
| Done | All applicable acceptance criteria are satisfied |

Issues #1–#4 should not be closed merely because
their Category A tasks have been completed.

Deferred and experimental requirements must also
be resolved where applicable.

---

## 15. Pending Lecturer Clarification

The following technical questions remain unresolved:

- [ ] Acceptability of sequential Next-City Prediction.
- [ ] Acceptability of Nearest Neighbor and 2-opt
      for reference routes and supervised labels.
- [ ] Sufficiency of different starting cities or
      the need for additional problem instances.
- [ ] Acceptability of PyTorch built-in optimizers.

The team may undertake agreed low-risk implementation
without waiting for answers to these questions.

Experimental implementation must remain modular
and replaceable.

The team must not claim that the lecturer has
approved an unresolved technical decision.

---

## 16. Lecturer Feedback and Change Management

When lecturer feedback is received:

1. Record the feedback accurately.
2. Identify the affected technical decisions.
3. Identify affected members and source files.
4. Assess compatibility with existing implementations.
5. Determine the required changes.
6. Discuss the changes with affected members.
7. Update the Shared Interface Agreement.
8. Update this development plan where necessary.
9. Update the affected GitHub issues.
10. Execute the relevant tests again.

Existing implementations should be preserved
where they remain compatible with the revised design.

Changes must be coordinated rather than introduced
independently without notifying affected members.

---

## 17. Risk Management

| Risk | Mitigation |
|---|---|
| Delayed lecturer response | Proceed with agreed low-risk tasks |
| Rejected classification formulation | Maintain configurable interfaces |
| Rejected 2-opt approach | Preserve independent Nearest Neighbor implementation |
| Insufficient distinct tours | Test dataset feasibility before final training |
| Dataset leakage | Group equivalent tours and inspect overlapping states |
| Limited generalization | Restrict conclusions to evaluated instances |
| Built-in optimizers not accepted | Maintain replaceable optimizer implementations |
| Member dependency delays | Use independent mock components |
| Interface incompatibility | Follow shared contracts and execute interface tests |
| Git merge conflicts | Maintain file ownership and reviewed pull requests |
| Unfair optimizer comparison | Maintain controlled experimental conditions |
| Incorrect experimental reporting | Separate mock, smoke-test and final results |
| Premature issue closure | Verify all applicable acceptance criteria |

---

## 18. Documentation and Academic Integrity

Each member must maintain documentation covering:

- Assigned implementation
- Algorithm selection and justification
- Mathematical formulation where applicable
- Computational complexity
- Testing methodology
- Test results
- Technical limitations
- External references
- Relevant AI tool usage

The coursework AI Tool Use Log requirements
must be followed.

Relevant AI prompts and full outputs must be
preserved according to the coursework guidelines.

All members must understand and be able to
explain their assigned implementations.

---

## 19. Implementation Authorization

### Category A Authorization

Category A implementation may begin when:

- [ ] The revised development plan has been reviewed.
- [ ] The team has agreed on the low-risk scope.
- [ ] Relevant shared interfaces have been agreed.
- [ ] The documentation baseline has been established.
- [ ] Assigned GitHub issues have been updated.

### Category B Authorization

Category B implementation may begin when:

- [ ] The team agrees to the experimental scope.
- [ ] Provisional decisions are clearly documented.
- [ ] Experimental components remain replaceable.
- [ ] Mock and experimental results remain separate.
- [ ] Relevant technical risks are understood.

### Category C Authorization

Category C implementation may begin when:

- [ ] Relevant technical decisions have been reviewed.
- [ ] Required dependencies are available.
- [ ] Shared interfaces are compatible.
- [ ] Relevant unit and interface tests have passed.
- [ ] Outstanding academic risks have been addressed.
- [ ] The team has authorized the relevant activity.

Authorization must not be assumed from the
preparation of this document alone.

---

## 20. Team Approval Status

| Member | Status |
|---|---|
| Member 1 | Proposed task classifications accepted; final plan review pending |
| Member 2 — Tharani | Pending |
| Member 3 — Jayen | Pending |
| Member 4 — Nadun | Pending |
| Lecturer | Clarification pending |

Each team member should review the revised plan
and provide feedback on their assigned responsibilities.

Formal team agreement must be recorded before
the revised implementation policy takes effect.

---

## 21. Current Development Status

| Activity | Status |
|---|---|
| Repository setup | Completed |
| Feature branch planning | Completed |
| GitHub issue creation | Completed |
| Project board setup | Completed |
| Initial Shared Interface Agreement | Prepared — Provisional |
| Lecture-Based Technical Review | Prepared — Provisional |
| Implementation task classification | Prepared |
| Revised Development Plan | Prepared — Pending Review |
| Team approval | Pending |
| Lecturer clarification | Pending |
| Low-risk implementation authorization | Pending |
| Experimental implementation authorization | Pending |
| Final system integration | Deferred |
| Final experiments | Deferred |

---

## 22. Version History

| Version | Date | Description |
|---|---|---|
| 0.1 | 2026-11-28 | Initial revised development plan |

---

End of Document
