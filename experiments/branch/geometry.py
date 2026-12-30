"""Five deterministic spatial folds using only station coordinates."""
import numpy as np

def split5(x):
    """Greedy k-means++ seeding, 3 local trials, 20 starts, Lloyd iterations."""
    x = np.array(x, dtype=np.float64)
    if x.shape != (55, 2) or len(np.unique(x, axis=0)) != 55:
        raise ValueError("Expected 55 different cell centres")
    x -= x.mean(axis=0)
    rng = np.random.RandomState(42)
    score = np.inf
    tol = np.var(x, axis=0).mean() * 1e-4
    for _ in range(20):
        centers = np.empty((5,2))
        centers[0] = x[rng.choice(len(x), p=np.full(len(x), 1 / len(x)))]
        nearest = ((x - centers[0])**2).sum(1)
        for k in range(1,5):
            candidates = np.searchsorted(nearest.cumsum(), rng.uniform(size=3) * nearest.sum())
            alternatives = ((x[None,:,:] - x[candidates,None,:])**2).sum(2)
            closest = np.minimum(alternatives, nearest)
            best = closest.sum(1).argmin()
            centers[k] = x[candidates[best]]
            nearest = closest[best]
        for iteration in range(300):
            z = ((x[:,None,:]-centers)**2).sum(2).argmin(1)
            if len(np.unique(z)) != 5:
                break
            new = np.array([x[z==i].mean(0) for i in range(5)])
            shift = ((centers-new)**2).sum()
            centers = new
            if shift <= tol:
                break
        if len(np.unique(z)) != 5:
            continue
        centers = centers[np.lexsort((centers[:,1], centers[:,0]))]
        dist = ((x[:,None,:]-centers)**2).sum(2)
        labels = dist.argmin(1)
        s = dist.min(1).sum()
        if s < score and len(np.unique(labels)) == 5:
            score, final = s, labels.copy()
    if not np.isfinite(score):
        raise RuntimeError("Could not construct five nonempty spatial folds")
    return [np.where(final==k)[0].tolist() for k in range(5)]

