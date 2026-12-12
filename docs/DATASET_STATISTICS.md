# Dataset Preparation and Reference Route Statistics

## 1. Dataset Overview

- Number of cities: 100
- Distance matrix dimensions: 100 × 100
- Reference route generation: Nearest Neighbor followed by 2-opt
- Total reference routes: 100
- Distinct equivalent tour groups: 91
- Input features per sample: 400
- Output classes: 100
- Total classification samples: 9,900
- Random seed: 42

## 2. Dataset Distribution

| Dataset | Routes | Distinct Groups | Samples | Percentage |
|---|---:|---:|---:|---:|
| Training | 70 | 61 | 6,930 | 70% |
| Validation | 15 | 15 | 1,485 | 15% |
| Testing | 15 | 15 | 1,485 | 15% |
| Total | 100 | 91 | 9,900 | 100% |

## 3. Equivalent Tour Leakage Verification

- Training–Validation overlap: 0
- Training–Testing overlap: 0
- Validation–Testing overlap: 0
- Verification status: PASSED

Equivalent tours, including rotations and reversals, were grouped before dataset splitting to prevent equivalent complete tours from appearing in different subsets.

## 4. Reference Route Quality

| Metric | Result |
|---|---:|
| Mean Nearest Neighbor distance | 1,015.79 |
| Mean optimized distance | 849.51 |
| Mean percentage improvement | 16.30% |
| Best optimized distance | 815.66 |
| Worst optimized distance | 893.40 |
| Improved routes | 100 |
| Worsened routes | 0 |

Reference route quality verification: PASSED.

## 5. Interpretation

Applying 2-opt improved all 100 Nearest Neighbor reference routes, achieving a mean per-route distance reduction of 16.30%. These results support the selection of Nearest Neighbor combined with 2-opt for generating reference routes and next-city classification labels.

## 6. Limitations

- The reference routes are heuristic solutions and are not guaranteed to be globally optimal.
- All samples originate from a single distance matrix.
- Equivalent tour grouping prevents complete-tour overlap but does not guarantee independence between individual routing states.
- Distance units are unspecified.
- These statistics describe reference route generation, not trained MLP performance.
