# Routing and Data Preparation — Complexity Analysis

## 1. Notation

- n: Number of cities
- m: Number of reference routes
- g: Number of distinct equivalent tour groups
- k: Number of complete 2-opt scanning passes
- r: Number of accepted 2-opt segment reversals
- P: Number of trainable MLP parameters

For reference route generation, k and r represent the maximum corresponding values per route.

## 2. Nearest Neighbor

The Nearest Neighbor algorithm repeatedly selects the closest unvisited city. The total number of candidate examinations is n(n − 1)/2.

- Time complexity: O(n²)
- Core auxiliary space complexity: O(n)
- Peak auxiliary space including matrix validation: O(n²)

## 3. 2-opt Optimization

Each complete scanning pass examines O(n²) candidate edge pairs. Calculating the distance difference requires O(1) time, while reversing an accepted route segment requires up to O(n) time.

- Time complexity: O(kn² + rn)
- Conservative upper bound: O(kn³)
- Core auxiliary space complexity: O(n)
- Peak auxiliary space including matrix validation: O(n²)

The algorithm accepts distance-improving moves but does not guarantee a globally optimal solution.

## 4. Reference Route Generation

One reference route is generated for each starting city using Nearest Neighbor followed by 2-opt.

- Time complexity: O(kn³ + rn²)
- Conservative upper bound: O(kn⁴)
- Space complexity: O(n²)

## 5. Equivalent Tour Grouping and Dataset Splitting

Canonical representations are used to identify equivalent tours, including rotations and reversals. Complete route groups are assigned to separate training, validation and testing subsets.

- Expected time complexity: O(mn + g log g)
- Space complexity: O(mn)

Since m = n and g ≤ n, both complexities simplify to O(n²), assuming standard hash-table performance.

## 6. Training Data Generation

Each reference route produces n − 1 classification samples, with each sample containing 4n input features.

The current implementation validates the distance matrix during every state encoding operation.

- Time complexity: O(mn³)
- Space complexity: O(mn²)

Since m = n:

- Time complexity: O(n⁴)
- Space complexity: O(n³)

## 7. MLP Route Prediction

A complete route requires n − 1 sequential next-city predictions. Each prediction includes state encoding, matrix validation, MLP forward propagation, visited-city masking and next-city selection.

- Time complexity: O(n³ + nP)
- Total space complexity: O(n² + P)

The final return to the starting city is performed deterministically.

## 8. Complexity Summary

| Operation | Time Complexity | Space Complexity |
|---|---|---|
| Nearest Neighbor | O(n²) | O(n²) |
| 2-opt | O(kn² + rn) | O(n²) |
| Reference route generation | O(kn³ + rn²) | O(n²) |
| Grouping and splitting | O(n²), expected | O(n²) |
| Training data generation | O(n⁴) | O(n³) |
| MLP route prediction | O(n³ + nP) | O(n² + P) |

The space bounds include relevant validation overhead and stored outputs. MLP prediction additionally includes stored model parameters.

## 9. Limitations and Potential Improvements

- Repeated distance matrix validation increases computational overhead during training data generation and route prediction.
- Validating the matrix once before repeated state encoding could reduce this overhead.
- The number of 2-opt improvement passes depends on the input instance.
- Reference routes are heuristic solutions rather than guaranteed globally optimal solutions.
- MLP route prediction complexity assumes standard dense-layer forward propagation.
- These are theoretical complexity bounds, not measured execution times.
- MLP training and optimizer update complexities are outside the scope of this section.
