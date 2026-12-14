# Member 3 final Category C experiment

This experiment runs the B2-selected configuration for each of the five
optimizers using the actual routing data, Member 2's model and loss/mask, and
Member 4's benchmark interface. The team leader's authorization to complete
the work was reported by Member 3.

## Run

From the repository root, using the project virtual environment:

```powershell
.\.venv\Scripts\python.exe experiments/member3_final/run_final_experiment.py
```

The runner reads `final_experiment_config.json` and writes results to the new
`results/member3_final/` directory. It refuses to overwrite a non-empty
results directory. Shared defaults in `src/config.py` are not modified.

## Controlled conditions

- Dataset splits: 70% training, 15% validation, and 15% held-out test, created
  with seed 42.
- Architecture: 400 input features, hidden layers 128 and 64, 100 output
  logits, ReLU activations.
- Loss and masking: masked Cross-Entropy with visited-city logits excluded.
- Training: 100 epochs, batch size 32, CPU, same initial model weights and
  seeded training batch order for every optimizer.
- Evaluation: validation after each epoch; held-out test and route evaluation
  after the fixed final epoch. Test metrics do not select configurations.
- Selection policy: highest B2 validation accuracy, then lowest validation
  loss to break accuracy ties.

The prior run in `results/member3_provisional_final/` is retained unchanged.
This run uses the same approved B2 configuration but writes a separate set of
final outputs.
