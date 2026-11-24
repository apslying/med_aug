"""Evaluation metrics. All thresholds are chosen on val and applied to test."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def per_class_ap(y, p):
    return np.array([average_precision_score(y[:, c], p[:, c]) if y[:, c].any() else np.nan for c in range(y.shape[1])])


def per_class_auroc(y, p):
    out = []
    for c in range(y.shape[1]):
        yc = y[:, c]
        out.append(roc_auc_score(yc, p[:, c]) if 0 < yc.sum() < len(yc) else np.nan)
    return np.array(out)


def sens_at_spec(y_val, p_val, y_test, p_test, target_spec=0.95):
    """Threshold = highest-TPR point on the val ROC with FPR <= 1 - target_spec; applied to test.
    roc_curve's first threshold is +inf (FPR = 0), so a valid point always exists; if only that point
    qualifies, the classifier predicts nothing positive and we report it as such (flag 'degenerate')."""
    fpr, tpr, thr = roc_curve(y_val, p_val)
    valid = np.flatnonzero(fpr <= 1 - target_spec)
    i = valid[-1]
    t = thr[i]
    degenerate = not np.isfinite(t)
    pred = p_test >= t
    pos, neg = y_test == 1, y_test == 0
    sens = float((pred & pos).sum() / max(pos.sum(), 1))
    spec = float((~pred & neg).sum() / max(neg.sum(), 1))
    return {"test_sens": sens, "test_spec": spec, "threshold": float(t) if not degenerate else None,
            "val_sens": float(tpr[i]), "val_spec": float(1 - fpr[i]), "degenerate": bool(degenerate)}


def best_f1_threshold(y, p):
    order = np.argsort(-p)
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    prec = tp / (tp + fp)
    rec = tp / max(ys.sum(), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec + 1e-12), 0)
    # only consider cut points where the score changes
    last = np.r_[ps[1:] != ps[:-1], True]
    i = np.flatnonzero(last)[np.argmax(f1[last])]
    return float(ps[i])


def f1_at(y, p, t):
    pred = p >= t
    tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum(); fn = (~pred & (y == 1)).sum()
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def ece(y, p, n_bins=15):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(y[m].mean() - p[m].mean())
    return float(total / len(y))


def reliability_curve(y, p, n_bins=15):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    conf, acc, count = [], [], []
    for b in range(n_bins):
        m = idx == b
        conf.append(float(p[m].mean()) if m.any() else None)
        acc.append(float(y[m].mean()) if m.any() else None)
        count.append(int(m.sum()))
    return {"conf": conf, "acc": acc, "count": count}
