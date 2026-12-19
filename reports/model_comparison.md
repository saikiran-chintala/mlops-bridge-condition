# Model Comparison

| Model | Size MB | Train time s | Predict ms | Train acc % | Val acc % | Gap % | Eligible | Status |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.0036 | 0.0234 | 5.9725 | 82.35 | 82.35 | -0.0 | Yes | eligible_but_below_accuracy_tolerance |
| Decision Tree | 0.0058 | 0.0086 | 5.0929 | 86.13 | 85.71 | 0.42 | Yes | champion |
| Random Forest | 0.5049 | 0.6853 | 71.0335 | 86.13 | 85.93 | 0.21 | Yes | finalist_runner_up |
| Gaussian NB | 0.0036 | 0.0073 | 4.7654 | 80.25 | 79.4 | 0.85 | Yes | eligible_but_below_accuracy_tolerance |
| SVM | 0.0384 | 0.0275 | 4.4919 | 85.08 | 83.2 | 1.88 | Yes | eligible_but_below_accuracy_tolerance |

**Champion:** Decision Tree
