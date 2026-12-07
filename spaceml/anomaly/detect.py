"""Turn prediction errors into anomaly intervals and score them.

A simplified version of the nonparametric dynamic thresholding of Hundman et al.
(2018): no labels are used to choose the threshold.
"""
import numpy as np


def smooth(errors, span=105):
    alpha = 2 / (span + 1)
    out = np.empty(len(errors))
    level = errors[0]
    for i, value in enumerate(errors):
        level += alpha * (value - level)
        out[i] = level
    return out


def intervals(mask):
    """Inclusive (start, end) pairs of each run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def choose_threshold(errors):
    """Pick mean + z*std where removing the points above it calms the series most."""
    mean, std = errors.mean(), errors.std()
    best, best_score = np.inf, 0.0
    for z in np.arange(2.5, 12.1, 0.5):
        threshold = mean + z * std
        above = errors > threshold
        if not above.any() or above.all():
            continue
        below = errors[~above]
        gain = (mean - below.mean()) / (mean + 1e-12) + (std - below.std()) / (std + 1e-12)
        score = gain / (above.sum() + len(intervals(above)) ** 2)
        if score > best_score:
            best, best_score = threshold, score
    return best


def prune(errors, found, minimum_drop=0.13):
    """Drop detections whose peak barely stands out from the next largest one."""
    if not found:
        return []
    normal = np.ones(len(errors), dtype=bool)
    for start, end in found:
        normal[start:end + 1] = False
    floor = errors[normal].max() if normal.any() else 0.0
    ranked = sorted(found, key=lambda i: errors[i[0]:i[1] + 1].max(), reverse=True)
    peaks = [errors[a:b + 1].max() for a, b in ranked] + [floor]
    keep = 0
    for i in range(len(ranked)):
        if (peaks[i] - peaks[i + 1]) / (peaks[i] + 1e-12) > minimum_drop:
            keep = i + 1
    return sorted(ranked[:keep])


def widen(found, length, pad):
    """Add `pad` steps either side of each interval and merge what then touches."""
    mask = np.zeros(length, dtype=bool)
    for start, end in found:
        mask[max(0, start - pad):end + pad + 1] = True
    return intervals(mask)


def detect(errors, floor=0.05, pad=50):
    """floor: smoothed errors below this are never anomalies (data is in [-1, 1])."""
    smoothed = smooth(errors)
    mask = smoothed > max(choose_threshold(smoothed), floor)
    # Widen before pruning, so the tails of a peak do not count as normal data.
    return prune(smoothed, widen(intervals(mask), len(errors), pad))


def count_matches(truth, found):
    """Sequence-level (true positives, false positives, false negatives)."""
    def overlap(a, b):
        return a[0] <= b[1] and b[0] <= a[1]

    tp = sum(any(overlap(t, f) for f in found) for t in truth)
    fp = sum(not any(overlap(t, f) for t in truth) for f in found)
    return tp, fp, len(truth) - tp
