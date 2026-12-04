# Member 2 — MLP Architecture and Loss Function

## Model architecture

The MLP receives 400 features describing the current routing state. These
features represent the current city, visited cities, normalized distances
from the current city, and the starting city.

The default architecture is 400 → 128 → 64 → 100, with ReLU after each hidden
layer and 66,084 trainable parameters. The forward pass takes a float32 tensor
of shape `(B, 400)` and returns raw logits of shape `(B, 100)`.

The `predict_scores` adapter adds a batch dimension to a single NumPy feature
vector, runs inference on the model's device without tracking gradients, and
returns 100 finite float32 scores. It restores the model's previous training
or evaluation mode.

## Architecture rationale

The two fully connected hidden layers combine the routing features. ReLU
allows the model to learn nonlinear relationships between them. The output
layer returns one raw logit per city so that the training code can apply the
visited-city mask before calculating Cross-Entropy.

## Visited-city masking and loss

A Boolean mask marks visited cities with `True`. Their logits are set to
negative infinity, while scores for available cities retain their original
values. The loss function computes mean Cross-Entropy from the masked logits
and supports backpropagation. It rejects invalid input shapes and data types,
invalid target indices, visited targets, and rows with no available city.

## Time complexity

For batch size B and layer widths d₀ through dₗ, the dense forward pass takes
O(B × Σ dᵢ₋₁dᵢ) time. Each dense layer multiplies its input batch by its weight
matrix. Computing the input and weight gradients in the backward pass has
the same asymptotic time complexity. Masking and Cross-Entropy each take
O(B × C) time for C output cities.

## Space complexity

The model stores Σ(dᵢ₋₁ × dᵢ + dᵢ) trainable parameters, including biases.
During training, the inputs and saved activations use O(B × Σ dᵢ) space.
Parameter gradients require space proportional to the number of trainable
parameters.

## Local verification

All 17 unit tests passed using mock inputs. The tests cover model output
shape and dtype, prediction scores and mode restoration, visited-city
masking, scalar loss, gradients, and invalid inputs.

A model configured with layer widths 8 → 16 → 4 → 3 returned an output of
shape `(2, 3)` for two mock inputs.

SGD, SGD with Momentum, Adam, RMSprop, and AdaGrad each produced a finite
loss and updated the model weights in a one-step smoke test. All five
started from the same initial weights and used the same mock batch.

## Limitations

The unit tests and one-step smoke tests verify local behavior and basic
optimizer compatibility. Route quality, convergence, and runtime comparisons
require integrated experiments with the coursework dataset.