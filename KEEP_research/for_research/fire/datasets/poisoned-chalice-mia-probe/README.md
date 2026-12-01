# Poisoned Chalice MIA Probe (ICSE 2027)

Gradient-boosted tree probe for white-box membership inference on code LLMs.

- File: `gbm_final.joblib` — joblib bundle with keys `model` (sklearn
  GradientBoostingClassifier) and `features` (list of 30 feature names).
- Features: 5 token-level log-prob stats + 18 hidden-state energy stats
  (relative depths, dimension-agnostic) + 7 sliding-window (256-token)
  partial-memory stats.
- Trained on the Poisoned-Chalice/ICSE-2027-public train split
  (49,040 files, 5 languages pooled).
- Local labeled-half performance: pooled AUC 0.644, TPR@1%FPR 0.051;
  online public LB 0.33223.

Load with:
```python
import joblib
bundle = joblib.load('/kaggle/input/poisoned-chalice-mia-probe/gbm_final.joblib')
model, features = bundle['model'], bundle['features']
```
