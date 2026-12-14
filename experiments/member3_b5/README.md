# Member 3 – B5: Experimental Review

## 1. Objective

The objective of this review is to evaluate the optimizer implementation alternatives, learning-rate selection methods, experimental limitations, and unresolved training and evaluation risks identified during the Member 3 optimizer experiments.

This review uses the findings from B1, B2, and the existing training implementation.

## 2. Review of Optimizer Implementation Alternatives

Five optimization algorithms were evaluated:

- Stochastic Gradient Descent (SGD)
- SGD with Momentum
- Adam
- RMSprop
- AdaGrad

The project uses PyTorch's built-in optimizer implementations through a shared optimizer factory.

### Implementation alternatives

**Option 1: PyTorch built-in optimizers**

Use the existing `torch.optim` implementations.

Advantages:
- Established and widely used implementations.
- Support for configurable optimizer parameters.
- Less custom code to maintain.
- Consistent integration with PyTorch model training.

Limitations:
- Optimizer behaviour depends on correct configuration.
- Internal implementation details are less directly controlled.
- Custom optimization behaviour requires additional implementation.

**Option 2: Custom optimizer implementations**

Implement optimization algorithms manually.

Advantages:
- Greater control over update equations.
- Easier to experiment with custom update rules.
- More direct visibility into optimizer calculations.

Limitations:
- Greater implementation and testing effort.
- Increased risk of numerical and implementation errors.
- More code to maintain and validate.

### Review outcome

The existing PyTorch optimizer approach is suitable for the coursework because it provides the five required algorithms while keeping the training implementation manageable.

Custom optimizer implementations are not currently necessary for the project requirements.

## 3. Limitations of the Built-in Optimizer Approach

The use of built-in optimizers has the following limitations:

- Performance depends on appropriate hyperparameter selection.
- Default parameters may not be optimal for the routing dataset.
- Different optimizers may require different learning rates and parameter configurations.
- Built-in optimizers do not automatically guarantee convergence.
- Numerical stability still depends on the model outputs, loss calculation, and training data.
- Custom optimization requirements may not be directly supported by the standard implementations.

The experiments address some of these limitations by comparing five optimizers and testing optimizer-specific parameters.

## 4. Review of Learning-Rate Selection Alternatives

The B2 learning-rate experiment compared three candidate learning rates for each optimizer using validation performance.

The following approaches were considered:

**Manual selection**

Select learning rates based on prior knowledge and controlled experimentation.

**Grid search**

Evaluate a predefined set of learning-rate candidates and compare validation results.

**Random search**

Evaluate randomly selected learning-rate values from a defined range.

**Learning-rate scheduling**

Adjust the learning rate during training according to a predefined schedule or validation behaviour.

### Review outcome

The existing B2 learning-rate sweep uses a controlled grid-search-style comparison with three candidate values per optimizer.

This provides a reproducible baseline for selecting learning rates. However, it does not guarantee a globally optimal learning rate because only a limited number of candidates were evaluated.

Random search and learning-rate scheduling remain possible future alternatives.

## 5. Unresolved Training and Evaluation Risks

The following risks remain relevant:

1. Only one controlled run was performed per experimental configuration.
2. A single random seed does not establish performance stability across different initializations.
3. Only a limited number of learning-rate and optimizer-specific parameter values were tested.
4. Validation performance may not represent performance on unseen routing instances.
5. Final test-set evaluation must remain separate from hyperparameter selection.
6. Optimizer performance may change with different datasets or model configurations.
7. Further route-quality evaluation may be required in addition to next-city prediction accuracy.

These limitations should be considered when interpreting the experimental results.

## 6. Shared Data and Training Interface Review

The existing project components were reviewed:

- `src/preprocessing.py` produces the 400-dimensional routing feature representation.
- `src/routing.py` generates training features and target labels.
- `src/benchmark.py` validates datasets and creates PyTorch data loaders.
- `src/loss.py` provides masked cross-entropy loss.
- `src/trainer.py` performs training and validation.
- `src/optimizers.py` provides the optimizer factory.

The current components use a consistent feature and target representation.

The trainer receives the model, data loaders, optimizer, and training configuration. The routing-specific mask is extracted from the agreed feature representation.

### Proposed shared-interface changes

No mandatory shared-interface changes are proposed at this stage.

The existing interfaces already support the current routing training workflow and the five optimizer implementations.

Any future interface changes should be agreed with the team before implementation to avoid breaking other members' components.

## 7. Overall Review Findings

The experiments show that optimizer selection and hyperparameter configuration influence the MLP routing model's validation performance.

Using the documented accuracy-first selection policy, Adam with beta values (0.9, 0.999) achieved the highest validation accuracy in the B2 parameter experiment. Validation loss breaks accuracy ties.

The existing PyTorch optimizer factory is appropriate for the current coursework implementation. The controlled learning-rate and parameter experiments provide evidence for configuration decisions.

However, further repeated-run testing and final test-set evaluation would provide stronger evidence of generalization and reproducibility.

## 8. Technical Design Review Status

This document records the technical findings and recommendations prepared for the Member 3 experimental review.

**Presentation status:** Member 3 reports presenting and discussing the
experimental findings and configuration with the team leader, who authorized
completion of the remaining Member 3 work. This record is based on the
assigned member's report; no separate meeting minutes or screenshot were
provided.

**Shared-interface outcome:** No mandatory changes proposed based on the reviewed current implementation.

## 9. Conclusion

The B5 review identifies the strengths and limitations of the existing optimizer approach, evaluates learning-rate selection alternatives, and records unresolved training and evaluation risks.

The existing shared training interface is considered suitable for the current implementation. No additional interface changes are proposed at this stage.
