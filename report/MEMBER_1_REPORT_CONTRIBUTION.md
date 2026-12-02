# Member 1 — Data Preparation and Routing Methodology

**Module:** PUSL2099 – Algorithms for Machine Learning

## 1. Mathematical Problem Formulation

The routing problem is formulated as a Travelling Salesman Problem (TSP) involving 100 cities represented by a symmetric distance matrix D.

The objective is to construct a complete tour that visits every city exactly once before returning to the starting city, while minimizing the total route distance.

The total distance is calculated by summing the distances between consecutive cities, including the final return to the starting city.

The proposed approach transforms the routing problem into a supervised next-city classification task using reference routes generated through Nearest Neighbor and 2-opt optimization.

The classification objective is a surrogate for the original distance minimization objective and does not guarantee a globally optimal solution.

## 2. Dataset Description and Preprocessing

The supplied dataset, `tsp_data_100_distance_matrix.csv`, contains pairwise distances between 100 cities.

| Attribute | Value |
|---|---:|
| Number of cities | 100 |
| Matrix dimensions | 100 × 100 |
| Minimum non-diagonal distance | 0.63 |
| Maximum distance | 126.80 |
| Mean non-diagonal distance | 53.60 |
| Missing values | 0 |
| Negative values | 0 |
| Symmetric matrix | Yes |
| Diagonal values | 0 |

The distance matrix is validated to ensure correct dimensions, finite numerical values, non-negative distances, symmetry and zero diagonal entries.

Maximum value normalization is applied by dividing each distance by the maximum matrix value, 126.80. This transforms the distance values into the range [0, 1].

The normalized matrix is converted to float32 for feature encoding. The original float64 distance matrix is retained for reference route generation and distance evaluation.

## 3. Feature Encoding and Target Labels

Each routing state is represented using a 400-dimensional input feature vector.

| Component | Dimensions | Feature indices |
|---|---:|---|
| Current city one-hot vector | 100 | 0–99 |
| Visited-city binary mask | 100 | 100–199 |
| Normalized distances from the current city | 100 | 200–299 |
| Starting city one-hot vector | 100 | 300–399 |
| Total | 400 | 0–399 |

The four components are concatenated into a single float32 feature vector.

Target labels are extracted from the reference routes, where each label represents the next unvisited city. Labels are stored as int64 integers ranging from 0 to 99.

Each complete reference route generates 99 classification samples. The final return to the starting city is excluded from target label generation because it is performed deterministically.

## 4. Reference Route Generation

### 4.1 Nearest Neighbor

The Nearest Neighbor algorithm constructs an initial tour by repeatedly selecting the closest unvisited city.

Equal-distance choices are resolved by selecting the lowest city index. After visiting all cities, the route is completed by returning to the starting city.

### 4.2 2-opt Optimization

The 2-opt algorithm improves the initial route by examining pairs of edges and reversing route segments when a distance-reducing replacement is identified.

A numerical tolerance of 10⁻⁸ is used when accepting improvements. Optimization continues until no further qualifying improvement is found.

Each of the 100 cities is used as a starting city, producing 100 reference routes.

### 4.3 Experimental Justification

| Metric | Result |
|---|---:|
| Mean Nearest Neighbor distance | 1,015.79 |
| Mean optimized distance | 849.51 |
| Mean per-route percentage improvement | 16.30% |
| Best optimized distance | 815.66 |
| Worst optimized distance | 893.40 |
| Improved routes | 100 |
| Worsened routes | 0 |

The results demonstrate that 2-opt improved all 100 initial routes. This supports the selection of Nearest Neighbor combined with 2-opt for generating supervised classification labels.

However, these reference routes are heuristic solutions and are not guaranteed to be globally optimal.

## 5. Dataset Splitting and Data Leakage Prevention

Canonical tour representations are used to identify equivalent routes that differ only by rotation or reversal.

The 100 reference routes were organized into 91 distinct equivalent tour groups. Grouped dataset splitting was performed using a random seed of 42 and a target ratio of 70:15:15.

Each equivalent tour group was assigned entirely to one subset. Classification samples were generated only after splitting the complete routes.

### 5.1 Dataset Distribution

| Dataset | Routes | Groups | Samples | Percentage |
|---|---:|---:|---:|---:|
| Training | 70 | 61 | 6,930 | 70% |
| Validation | 15 | 15 | 1,485 | 15% |
| Testing | 15 | 15 | 1,485 | 15% |
| Total | 100 | 91 | 9,900 | 100% |

### 5.2 Dataset Dimensions

| Dataset | Feature Matrix | Target Vector |
|---|---|---|
| Training | (6930, 400) | (6930,) |
| Validation | (1485, 400) | (1485,) |
| Testing | (1485, 400) | (1485,) |

### 5.3 Equivalent Tour Leakage Verification

| Comparison | Overlapping Groups |
|---|---:|
| Training–Validation | 0 |
| Training–Testing | 0 |
| Validation–Testing | 0 |

The verification confirmed that no equivalent complete-tour groups overlap between the three subsets.

The training subset is intended for model parameter learning, the validation subset for performance monitoring and model selection, and the testing subset for final performance evaluation.

## 6. MLP-Based Route Prediction

The proposed routing system generates complete tours through sequential next-city classification.

At each decision step, the current routing state is encoded as a 400-dimensional feature vector and passed to the MLP to obtain 100 raw prediction scores.

Previously visited cities are excluded by replacing their prediction scores with negative infinity. The unvisited city with the highest score is selected using the argmax operation.

Equal-score predictions are resolved by selecting the lowest eligible city index.

The selected city is appended to the route, and the current city and visited mask are updated.

For 100 cities, this process requires 99 next-city predictions. The starting city is then appended deterministically, producing a complete route containing 101 city indices.

## 7. Route Evaluation Metrics

Classification accuracy is complemented by route-based evaluation metrics.

### 7.1 Route Validity Rate

Route validity rate is calculated as the number of valid predicted routes divided by the total number of predicted routes.

### 7.2 Total Route Distance

Total route distance is calculated using the original distance matrix, including the final return to the starting city.

### 7.3 Distance Gap

Distance gap = Predicted distance − Reference distance.

### 7.4 Relative Distance Gap

Relative distance gap (%) = (Distance gap / Reference distance) × 100.

Positive values indicate longer predicted routes, while negative values indicate improvements over the corresponding reference routes.

Predicted and reference routes are compared using the same starting city.

Invalid predicted routes are excluded from distance-based averages but included when calculating the route validity rate. Relative distance gaps are undefined when the reference distance is zero.

These metrics measure practical routing performance rather than classification accuracy alone.

## 8. Algorithm Complexity Analysis

The following notation is used:

- n: Number of cities.
- m: Number of reference routes.
- g: Number of distinct tour groups.
- k: Number of complete 2-opt scanning passes.
- r: Number of accepted segment reversals.
- P: Number of trainable MLP parameters.

For reference route generation, k and r represent the maximum corresponding values per route.

| Operation | Time Complexity | Space Complexity |
|---|---|---|
| Nearest Neighbor | O(n²) | O(n²) |
| 2-opt | O(kn² + rn) | O(n²) |
| Reference route generation | O(kn³ + rn²) | O(n²) |
| Grouping and splitting | O(n²), expected | O(n²) |
| Training data generation | O(n⁴) | O(n³) |
| MLP route prediction | O(n³ + nP) | O(n² + P) |

Nearest Neighbor examines n(n − 1)/2 candidate cities across all selection steps.

Each complete 2-opt scanning pass examines O(n²) edge pairs. Distance difference calculations require constant time, while accepted segment reversals require up to O(n) time.

Equivalent tour grouping and splitting require O(mn + g log g) expected time under standard hash-table performance. Since m = n and g ≤ n, this simplifies to O(n²).

Training data generation produces m(n − 1) classification samples. Repeated distance matrix validation requires O(n²) time per state encoding, resulting in O(n⁴) time when m = n.

MLP-based route prediction requires n − 1 sequential forward passes. Each prediction requires O(n² + P) time, including matrix validation and dense-layer forward propagation.

The space bounds include relevant validation overhead and stored outputs. MLP prediction additionally includes stored model parameters.

These are theoretical complexity bounds rather than measured execution times.

## 9. Limitations and Future Improvements

The proposed routing system uses reference routes generated from a single distance matrix. Therefore, generalization to unseen routing instances has not been established.

The reference routes are heuristic solutions, and their quality influences the supervised target labels.

Although equivalent complete tours are separated across dataset subsets, similarities between individual routing states may remain.

Sequential next-city prediction may introduce error accumulation, where incorrect decisions affect subsequent routing states.

Higher classification accuracy does not necessarily result in shorter predicted routes.

Repeated distance matrix validation also introduces computational overhead during state encoding.

Potential future improvements include:

- Evaluating additional distance matrices.
- Investigating alternative reference route optimization methods.
- Conducting experiments using multiple random seeds.
- Reducing redundant matrix validation.
- Investigating distance-aware learning objectives.

## 10. Pending Integration and Experimental Verification

The routing implementation has been developed independently using the shared interface design.

Integration with the actual MLP model, optimizer training procedures and benchmarking components remains necessary.

Final classification accuracy, training loss, execution time and predicted route quality must be obtained from the integrated system before completing the final coursework report.