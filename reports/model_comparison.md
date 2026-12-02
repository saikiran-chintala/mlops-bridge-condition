# Model Comparison

| Model | Size MB | Train time s | Predict ms | Train acc % | Val acc % | Gap % | Eligible | Status |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.0034 | 0.0282 | 3.5891 | 84.78 | 84.15 | 0.63 | Yes | eligible_but_below_accuracy_tolerance |
| Decision Tree | 0.0054 | 0.0069 | 3.4972 | 89.64 | 86.68 | 2.96 | Yes | eligible_but_below_accuracy_tolerance |
| Random Forest | 0.3556 | 0.3391 | 95.6083 | 90.27 | 87.73 | 2.54 | Yes | champion |
| Gaussian NB | 0.0036 | 0.0092 | 6.8837 | 86.26 | 85.82 | 0.44 | Yes | eligible_but_below_accuracy_tolerance |
| SVM | 0.0158 | 0.0566 | 6.1332 | 84.78 | 84.35 | 0.43 | Yes | eligible_but_below_accuracy_tolerance |

**Champion:** Random Forest
