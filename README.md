# Conditional Wasserstein Autoencoder vs LREnKF

Reproduction of experiments from the CWAE paper comparing Conditional Wasserstein Autoencoders
(CWAE1, CWAE2, CWAE3) against the LREnKF baseline on three synthetic and physics-based conditional
sampling problems.

## Experiments

| ID | Title |
|---|---|
| exp_1 | Nonlinear Manifold Conditional Sampling |
| exp_2 | Spherical Posterior Synthetic Example |
| exp_3 | High-Dimensional Incompressible Flow Field Reconstruction |

## Repository Structure

```
├── data/           # Data generation utilities (synthetic simulators)
├── src/
│   ├── models/     # CWAE model modules (encoders, decoders, discriminator)
│   ├── baselines/  # LREnKF baseline implementation
│   ├── metrics/    # Wasserstein-2, relative MSE, SIR reference posterior
│   └── utils/      # Common training utilities
├── exp/            # Experiment runner scripts
├── tests/          # pytest unit and integration tests
├── results/        # Output metrics, plots, RESULTS.md
└── README.md
```

## Usage

```bash
pip install -r requirements.txt

# Run all experiments
python exp/run_all.py

# Run individual experiments
python exp/exp1_manifold.py
python exp/exp2_spherical.py
python exp/exp3_flow.py

# Run tests
pytest tests/ -v
```

## Dependencies

- PyTorch (neural network models)
- POT / Python Optimal Transport (Wasserstein-2 computation)
- NumPy, SciPy (simulation and numerical utilities)
- Matplotlib (visualization)
- Optuna (hyperparameter tuning)

## Notes

- The nonlinear embedding ψ for exp_1 is a custom smooth function (tanh-based),
  labeled as approximation since the exact paper formula was not publicly available.
- LREnKF is implemented from scratch following the standard ensemble Kalman filter
  with low-rank update as described in the benchmark literature.
- All results averaged over 10 independent simulation seeds.

## Results

See `results/RESULTS.md` for full experiment metrics and figures.
