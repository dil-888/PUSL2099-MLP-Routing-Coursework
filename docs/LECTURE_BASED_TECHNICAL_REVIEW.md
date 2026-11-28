
# Lecture-Based Technical Review

## PUSL2099 — Algorithms for Machine Learning
### Intelligent Routing & Decision System

| Document Information | Details |
|---|---|
| Version | 0.1 |
| Date | 28 November 2026 |
| Prepared by | Member 1 |
| Status | Provisional — Pending Team Review |
| Related Pull Request | PR #5 |
| Related Document | Shared Interface Agreement v0.1 |
| Lecturer Confirmation | Pending |

---

## 1. Purpose

This document evaluates the proposed technical approach against
the available PUSL2099 lecture materials and coursework guidelines.

The objectives are to:

- Establish theoretical support for the proposed system.
- Identify decisions supported by the coursework guidelines.
- Distinguish taught concepts from proposed technical extensions.
- Identify low-risk development activities.
- Reduce unnecessary delays while awaiting lecturer clarification.
- Minimize potential implementation rework.

This document does not represent formal lecturer approval.

---

## 2. Reference Materials

The following materials were reviewed:

1. Lecture 01 — Introduction to Algorithms & Analysis
2. Lecture 02 — Decision Problems and Complexity Classes
3. Lecture 04 — Algorithmic Strategies
4. Lecture 10 — Perceptron and Artificial Neural Networks
5. Lecture 11 — Multilayer Perceptrons
6. PUSL2099 Coursework Guidelines (Provisional)

The proposed design is based on Shared Interface Agreement v0.1.

---

## 3. Lecture-Based Theoretical Foundation

### 3.1 Lecture 01 — Introduction to Algorithms & Analysis

Relevant concepts:

- Algorithm correctness
- Algorithm efficiency
- Algorithm clarity
- Time complexity
- Space complexity
- Big-O notation

Application to the coursework:

- Validate the correctness of generated routes.
- Analyze routing algorithm complexity.
- Analyze MLP forward and backward propagation.
- Analyze optimizer parameter-update complexity.
- Compare theoretical complexity with empirical execution times.

Reference: Lecture 01, pages 5 and 10–19.

### 3.2 Lecture 02 — Complexity Classes

Relevant concepts:

- Decision problems
- Optimization problems
- Polynomial-time complexity
- Exponential-time complexity
- Complexity classes P, NP and EXP

Application to the coursework:

- Formulate the routing problem as an optimization problem.
- Understand the computational difficulty of finding optimal tours.
- Distinguish optimization problems from decision problems.
- Justify the use of practical heuristic approaches.

The optimization version of TSP is NP-hard, while its standard
decision version is NP-complete.

Reference: Lecture 02, pages 9–14.

### 3.3 Lecture 04 — Algorithmic Strategies

Relevant concepts:

- Brute-force strategy
- Traveling Salesperson Problem (TSP)
- Factorial search-space growth
- Greedy algorithms
- Candidate selection
- Feasibility checking

The lecture explicitly discusses the computational difficulty
of solving a 100-city TSP using brute force.

The lecture also introduces greedy search as a practical
algorithmic strategy for TSP.

Application to the coursework:

- Use Nearest Neighbor as a greedy routing heuristic.
- Select the next city from unvisited candidates.
- Prevent repeated city visits.
- Generate complete tours that return to the starting city.
- Evaluate route distance and computational efficiency.

Reference: Lecture 04, pages 3–8.

### 3.4 Lecture 10 — Perceptron

Relevant concepts:

- Numerical input features
- Trainable weights and biases
- Weighted input computation
- Target labels
- Prediction error
- Learning rate
- Limitations of single-layer perceptrons

Application to the coursework:

- Represent routing states as numerical feature vectors.
- Define supervised classification targets.
- Understand trainable network parameters.
- Understand the role of learning rates.
- Justify the use of a multilayer neural network.

Reference: Lecture 10, pages 6–15.

### 3.5 Lecture 11 — Multilayer Perceptron

Relevant concepts:

- Fully connected feedforward networks
- Input, hidden and output layers
- Nonlinear activation functions
- ReLU activation
- Forward propagation
- Loss functions

Application to the coursework:

- Construct an MLP classification network.
- Use nonlinear hidden layers.
- Implement forward propagation.
- Calculate prediction loss.
- Evaluate classification performance.

The lecture introduces MSE and Binary Cross-Entropy.
Multiclass Cross-Entropy is a proposed extension suitable
for the intended multiclass classification formulation.

Reference: Lecture 11, pages 4–7.

---

## 4. Review of Pending Technical Decisions

### 4.1 Next-City Prediction

Proposed approach:

The MLP predicts the next unvisited city based on the
current routing state.

Predictions are repeated until all cities have been visited.
The starting city is appended to complete the tour.

The proposed input representation includes:

- Current city
- Visited-city mask
- Normalized distances from the current city
- Starting city

The proposed output contains one classification score
for each city.

Supporting evidence:

- Lecture 04 introduces sequential greedy decision-making.
- Lecture 11 introduces MLP architecture and prediction.
- Coursework Task 1 requires an MLP classification network
  producing decision route predictions.

Assessment:

The approach is technically reasonable but is not explicitly
specified by the lecture materials or coursework guidelines.

Decision: PROCEED WITH CAUTION

Develop a configurable experimental prototype.
Keep the final classification formulation provisional.

---

### 4.2 Nearest Neighbor and 2-opt

Proposed approach:

- Generate initial reference routes using Nearest Neighbor.
- Experiment with 2-opt to improve route quality.
- Extract supervised next-city labels from reference routes.

Supporting evidence:

Lecture 04 introduces greedy search for TSP and explains
why exhaustive search is impractical for large instances.

Nearest Neighbor is a practical application of the
greedy strategy.

Limitations:

- 2-opt is not explicitly covered in the supplied lectures.
- Heuristic-generated training labels are a proposed method.
- Neither heuristic guarantees a globally optimal tour.

Decision:

- Nearest Neighbor: PROCEED
- 2-opt: PROVISIONAL
- Heuristic-generated training labels: PROVISIONAL

Implement Nearest Neighbor independently.
Keep 2-opt modular and replaceable.

---

### 4.3 Dataset Generation

The coursework guidelines state:

> The Given dataset contains one possible instance for this work.
> Synthetic data generation or the testing of hypothesis is up
> to the student group's decision.

Proposed approach:

- Use the supplied 100-city distance matrix.
- Generate reference routes from different starting cities.
- Extract routing-state and next-city training pairs.
- Separate training, validation and testing routes.
- Group equivalent tours before dataset splitting.

If one complete reference route is generated for each of
the 100 starting cities, up to 9,900 next-city samples
can be extracted.

However, these samples originate from the same distance
matrix and do not represent 9,900 independent TSP instances.

Required checks:

- Number of distinct reference tours
- Equivalent-tour duplication
- Dataset split feasibility
- Overlapping routing states
- Potential data leakage
- Class distribution
- Generalization limitations

Decision: PROCEED WITH DATA GENERATION EXPERIMENTS

The final dataset strategy remains subject to experimental
findings and team review.

Reference: Coursework Guidelines, page 3.

---

### 4.4 PyTorch Built-in Optimizers

Coursework Task 2 requires students to implement or
configure five distinct optimization algorithms.

Proposed implementations:

| Optimizer | PyTorch Configuration |
|---|---|
| SGD | torch.optim.SGD |
| SGD with Momentum | torch.optim.SGD with momentum |
| Adam | torch.optim.Adam |
| RMSprop | torch.optim.RMSprop |
| AdaGrad | torch.optim.Adagrad |

The wording "implement or configure" supports the use
of configurable optimizer implementations.

However, the supplied lecture notes and coursework
guidelines do not explicitly name PyTorch as an approved
framework.

Required academic analysis:

- Mathematical update equations
- Optimizer parameter settings
- Per-parameter computational complexity
- Memory requirements
- Convergence behavior
- Empirical performance comparison

Decision: PROCEED WITH DOCUMENTATION

Keep optimizer creation modular so that implementations
can be replaced if required.

Reference: Coursework Guidelines, pages 3–4.

---

## 5. Proposed MLP Architecture Review

| Component | Proposed Design | Evidence Status |
|---|---|---|
| Network type | Fully connected MLP | Lecture-supported |
| Input size | 400 features | Proposed design |
| Hidden layers | 128 and 64 neurons | Proposed design |
| Hidden activation | ReLU | Lecture-supported |
| Output size | 100 classes | Proposed design |
| Output representation | Raw logits | Proposed extension |
| Loss function | Multiclass Cross-Entropy | Proposed extension |
| Visited-city masking | Enabled | Proposed extension |

The proposed architecture is:

400 -> 128 -> 64 -> 100

The architecture should remain configurable.

The selected feature dimensions, hidden-layer sizes and
output representation are not prescribed by the lectures.

Final architecture selection must be justified through
technical reasoning and experimental evaluation.

---

## 6. Low-Risk Development Activities

The following activities are recommended for implementation
after team agreement on the revised development plan.

### 6.1 Member 1 — Data Preprocessing and Routing

- [ ] Implement CSV loading.
- [ ] Validate distance matrix dimensions and labels.
- [ ] Validate numerical values and matrix properties.
- [ ] Implement distance normalization.
- [ ] Implement Nearest Neighbor.
- [ ] Implement route validity checking.
- [ ] Implement total route distance calculation.
- [ ] Develop independent unit tests.

Experimental activities:

- 2-opt route improvement
- Reference-route generation
- Feature encoding
- Training-label generation
- Dataset splitting

### 6.2 Member 2 — MLP Architecture and Loss

- [ ] Implement a configurable MLP.
- [ ] Implement nonlinear hidden layers.
- [ ] Implement forward propagation.
- [ ] Test network input and output dimensions.
- [ ] Test using independent mock data.
- [ ] Document mathematical network formulation.

Experimental activities:

- Multiclass Cross-Entropy
- Visited-city masking
- Next-city prediction interface

### 6.3 Member 3 — Optimizers and Training

- [ ] Develop a modular optimizer factory.
- [ ] Configure the five required optimizers.
- [ ] Develop a reusable training loop.
- [ ] Implement training time measurement.
- [ ] Test using mock models and datasets.
- [ ] Document optimizer update equations.

Experimental activities:

- Learning-rate selection
- Optimizer-specific parameter configuration
- Training behavior with the proposed routing formulation

### 6.4 Member 4 — Benchmarking and Visualization

- [ ] Define benchmark result structures.
- [ ] Develop accuracy calculation utilities.
- [ ] Develop execution-time comparison utilities.
- [ ] Develop loss convergence visualizations.
- [ ] Develop accuracy comparison visualizations.
- [ ] Test using mock experimental results.

Experimental activities:

- Route-quality comparison
- Final model integration
- Full optimizer benchmarking

---

## 7. Fair Experimental Comparison

The coursework requires identical:

- Epoch counts
- Batch sizes
- Initial weight settings

The proposed experimental controls additionally include:

- Identical dataset splits
- Identical network architecture
- Identical loss formulation
- Controlled random seeds
- Consistent batch ordering
- Consistent execution environment
- Consistent timing methodology
- Independent optimizer states

These additional controls are intended to improve the
validity and reproducibility of the comparison.

---

## 8. Technical Decision Summary

| Technical Component | Recommended Status |
|---|---|
| TSP formulation | Proceed |
| CSV loading and validation | Proceed |
| Distance normalization | Proceed |
| Nearest Neighbor | Proceed |
| Route validation | Proceed |
| Route distance calculation | Proceed |
| 2-opt | Provisional |
| Next-City Prediction | Provisional |
| Dataset generation experiments | Proceed |
| Final dataset formulation | Provisional |
| Configurable MLP architecture | Proceed |
| Multiclass Cross-Entropy | Provisional |
| Visited-city masking | Provisional |
| PyTorch optimizer configuration | Proceed with documentation |
| Generic training framework | Proceed |
| Benchmarking framework | Proceed |
| Mock-based independent testing | Proceed |
| Final integrated training | Pending design review |
| Final experimental results | Pending integration |

"Proceed" indicates a recommendation for low-risk
development, not formal lecturer or team approval.

---

## 9. Risks and Limitations

| Risk | Proposed Mitigation |
|---|---|
| Lecturer recommends a different classification formulation | Keep model and routing interfaces modular |
| 2-opt is considered unsuitable | Maintain an independent Nearest Neighbor implementation |
| Insufficient distinct reference tours | Evaluate dataset feasibility before final training |
| Data leakage | Group equivalent tours and inspect overlapping states |
| Limited generalization | Restrict conclusions to evaluated instances |
| Built-in optimizers are not accepted | Maintain replaceable optimizer interfaces |
| High accuracy but poor route quality | Evaluate classification and route quality separately |
| Team members become dependent on unfinished modules | Use agreed interfaces and independent mock tests |
| Premature design finalization | Maintain provisional status and review changes |

---

## 10. Revised Development Recommendation

The lecture materials and coursework guidelines provide
sufficient theoretical support to recommend selected
low-risk development activities.

The team should:

1. Review this document.
2. Complete the outstanding Shared Interface Agreement reviews.
3. Discuss and resolve technical concerns.
4. Revise the Shared Interface Agreement where necessary.
5. Agree on the permitted low-risk implementation scope.
6. Update the assigned GitHub issues.
7. Begin modular implementation on individual feature branches.
8. Keep experimental decisions provisional.
9. Review lecturer feedback when received.
10. Finalize the integrated design before final experiments.

---

## 11. Pending Lecturer Clarification

The following questions remain open:

- [ ] Is sequential Next-City Prediction an acceptable
      MLP classification formulation?
- [ ] Can Nearest Neighbor and 2-opt generate reference
      routes and supervised training labels?
- [ ] Are different starting cities sufficient for the
      intended evaluation, or are additional instances recommended?
- [ ] Are PyTorch built-in optimizer implementations acceptable?

The lecture-based review does not replace lecturer clarification.

---

## 12. Approval Status

| Reviewer | Status |
|---|---|
| Member 1 | Technical review prepared |
| Member 2 | Pending |
| Member 3 | Pending |
| Member 4 | Pending |
| Lecturer | Clarification pending |

This document remains provisional until the team completes
its review.

No formal lecturer approval is claimed.

---

## 13. Academic Integrity

All team members must understand and justify their
implemented algorithms.

All external references must be appropriately cited.

AI-assisted explanations, code generation and debugging
must be documented in accordance with the coursework
AI Tool Use Log requirements, including prompts and
full outputs.

---

## 14. Version History

| Version | Date | Description |
|---|---|---|
| 0.1 | 2026-11-28 | Initial lecture-based technical review |

---

End of Document
