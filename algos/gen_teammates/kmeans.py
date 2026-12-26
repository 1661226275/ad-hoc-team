"""Pure-numpy deterministic k-means++ and silhouette model selection (no sklearn dependency)."""
import numpy as np


def _pairwise_sq_dists(A, B):
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    return np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)


def _kmeans_pp_init(X, k, rng):
    N = X.shape[0]
    centers = np.empty((k, X.shape[1]), dtype=np.float64)
    first = int(rng.integers(N))
    centers[0] = X[first]
    d2 = _pairwise_sq_dists(X, centers[0:1])[:, 0]
    for c in range(1, k):
        total = float(d2.sum())
        if total <= 1e-18:
            idx = int(rng.integers(N))
        else:
            probs = d2 / total
            idx = int(rng.choice(N, p=probs))
        centers[c] = X[idx]
        d2 = np.minimum(d2, _pairwise_sq_dists(X, centers[c:c + 1])[:, 0])
    return centers


def kmeans_pp(X, k, rng, n_init=10, max_iter=100):
    """Run k-means++ `n_init` times, return (labels [N], centers [k, D], inertia)."""
    X = np.asarray(X, dtype=np.float64)
    N, D = X.shape
    k = int(k)
    best = None
    for _ in range(int(n_init)):
        centers = _kmeans_pp_init(X, k, rng)
        labels = np.zeros(N, dtype=np.int64)
        for _it in range(int(max_iter)):
            d2 = _pairwise_sq_dists(X, centers)
            new_labels = np.argmin(d2, axis=1)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if mask.any():
                    centers[c] = X[mask].mean(axis=0)
                else:
                    # Re-seed empty cluster from farthest point
                    min_d2 = d2[np.arange(N), labels]
                    centers[c] = X[int(np.argmax(min_d2))]
        d2 = _pairwise_sq_dists(X, centers)
        labels = np.argmin(d2, axis=1)
        inertia = float(d2[np.arange(N), labels].sum())
        if best is None or inertia < best[2]:
            best = (labels.copy(), centers.copy(), inertia)
    return best


def silhouette_score_np(X, labels, max_samples=2000, rng=None):
    """Mean Euclidean silhouette score (subsampled cleanly when N > max_samples)."""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= len(X):
        return -1.0
    if len(X) > int(max_samples):
        if rng is None:
            rng = np.random.default_rng(0)
        idx = rng.choice(len(X), size=int(max_samples), replace=False)
        X = X[idx]
        labels = labels[idx]
        uniq = np.unique(labels)
        if len(uniq) < 2:
            return -1.0

    dists = np.sqrt(_pairwise_sq_dists(X, X))
    N = len(X)
    a = np.zeros(N, dtype=np.float64)
    b = np.full(N, np.inf, dtype=np.float64)
    for c in uniq:
        mc = labels == c
        cnt = int(mc.sum())
        if cnt > 1:
            a[mc] = dists[np.ix_(mc, mc)].sum(axis=1) / float(cnt - 1)
        else:
            a[mc] = 0.0
        for o in uniq:
            if o == c:
                continue
            mo = labels == o
            mean_to_o = dists[np.ix_(mc, mo)].mean(axis=1)
            b[mc] = np.minimum(b[mc], mean_to_o)
    denom = np.maximum(a, b)
    s = np.where(denom > 1e-12, (b - a) / denom, 0.0)
    return float(s.mean())


def select_kmeans_silhouette(X, k_min=2, k_max=10, rng=None, n_init=10, max_iter=100):
    """Search k in [k_min, k_max] and pick k maximizing silhouette score.

    Returns dict(k, labels, centers, silhouette, scores).
    """
    X = np.asarray(X, dtype=np.float64)
    if rng is None:
        rng = np.random.default_rng(0)
    n_unique = len(np.unique(np.round(X, decimals=8), axis=0))
    k_lo = max(2, int(k_min))
    k_hi = min(int(k_max), n_unique, max(2, len(X) - 1))
    scores = {}
    best = None
    for k in range(k_lo, k_hi + 1):
        labels, centers, _ = kmeans_pp(X, k, rng, n_init=n_init, max_iter=max_iter)
        uniq = np.unique(labels)
        if len(uniq) < 2:
            scores[k] = -1.0
            continue
        sc = silhouette_score_np(X, labels, rng=rng)
        scores[k] = float(sc)
        if best is None or sc > best["silhouette"]:
            # Compact labels to 0..len(uniq)-1 if any cluster collapsed
            if len(uniq) < k:
                remap = {int(old): i for i, old in enumerate(uniq)}
                labels = np.array([remap[int(l)] for l in labels], dtype=np.int64)
                centers = np.stack([X[labels == i].mean(axis=0) for i in range(len(uniq))], axis=0)
            best = {
                "k": int(len(uniq)),
                "labels": labels,
                "centers": centers,
                "silhouette": float(sc),
                "scores": dict(scores),
            }
    if best is None:
        labels = np.zeros(len(X), dtype=np.int64)
        centers = X.mean(axis=0, keepdims=True)
        best = {"k": 1, "labels": labels, "centers": centers, "silhouette": -1.0, "scores": dict(scores)}
    return best
