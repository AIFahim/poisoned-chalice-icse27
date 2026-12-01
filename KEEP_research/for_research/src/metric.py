"""MIA metrics: ROC-AUC and TPR at fixed low FPR (the MIA-standard metric)."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

def tpr_at_fpr(labels, scores, target_fpr):
    fpr, tpr, _ = roc_curve(labels, scores)
    # highest TPR achievable without exceeding target_fpr
    ok = fpr <= target_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0

def evaluate(labels, scores):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    m = ~np.isnan(scores)
    labels, scores = labels[m], scores[m]
    return {
        "n": int(len(labels)),
        "auc": float(roc_auc_score(labels, scores)),
        "tpr@5%fpr": tpr_at_fpr(labels, scores, 0.05),
        "tpr@1%fpr": tpr_at_fpr(labels, scores, 0.01),
        "tpr@0.1%fpr": tpr_at_fpr(labels, scores, 0.001),
    }
