"""Data generation and loading: synthetic instances, Olivetti faces,
natural images, Shepp-Logan phantom (design §5.2/§5.3)."""
from __future__ import annotations

import numpy as np

__all__ = ["gaussian_matrix", "conditioned_matrix", "synthetic_instance",
           "load_olivetti", "olivetti_splits", "load_natural_patches",
           "load_shepp_logan"]


def gaussian_matrix(m, n, seed):
    """A ~ N(0, 1/m) so that columns have unit expected norm."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((m, n)) / np.sqrt(m)


def conditioned_matrix(m, n, kappa, seed):
    """A = U diag(sig) V^T with sig log-spaced in [1/kappa, 1]:
    cond(A) = kappa (amendment A1: spectral conditioning of the measurement
    matrix, since the Lasso objective is not strongly convex for m < n)."""
    rng = np.random.default_rng(seed)
    U = np.linalg.qr(rng.standard_normal((m, m)))[0]
    V = np.linalg.qr(rng.standard_normal((n, m)))[0]
    t = np.log10(max(float(kappa), 1.0))
    sig = np.logspace(0.0, -t, m)
    return U @ (sig[:, None] * V.T)


def synthetic_instance(n, m, k, noise_rel=0.0, seed=0, kappa=None):
    """Returns (A, y, xstar, support). k-sparse Gaussian xstar; noise
    sigma = noise_rel * ||Axstar||_2 (design E5a)."""
    rng = np.random.default_rng(seed)
    A = gaussian_matrix(m, n, seed) if kappa is None else conditioned_matrix(m, n, kappa, seed)
    sup = rng.choice(n, size=int(k), replace=False)
    sup.sort()
    xstar = np.zeros(n)
    xstar[sup] = rng.standard_normal(k)
    y = A @ xstar
    sigma = noise_rel * float(np.linalg.norm(y))
    if sigma > 0:
        y = y + sigma * rng.standard_normal(m)
    return A, y, xstar, sup


def load_olivetti(data_home="data"):
    """400 faces, 64x64, ordered by subject (40 subjects x 10 poses)."""
    from sklearn.datasets import fetch_olivetti_faces
    ds = fetch_olivetti_faces(data_home=str(data_home), shuffle=False,
                              download_if_missing=True)
    images = np.asarray(ds.images, dtype=np.float64)
    targets = np.asarray(ds.target)
    return images, targets


def olivetti_splits(images, targets, val_subjects=(0, 1), test_subjects=tuple(range(2, 12))):
    """Subject-based split (amendment B4): no face appears in both val and test."""
    val = np.isin(targets, val_subjects)
    test = np.isin(targets, test_subjects)
    return images[val], images[test]


def _to_gray01(img):
    from skimage import color
    if img.ndim == 3:
        img = color.rgb2gray(img)
    img = img.astype(np.float64)
    lo, hi = img.min(), img.max()
    if hi - lo > 1e-12:
        img = (img - lo) / (hi - lo)
    return img


def load_natural_patches(patch_size=128, patches_per_image=5, seed=0):
    """4 bundled skimage images (512x512) -> 4 x patches_per_image random
    128x128 patches (seeded). Returns a flat list."""
    from skimage import data
    patches = []
    for i, name in enumerate(["camera", "astronaut", "brick", "grass"]):
        img = _to_gray01(getattr(data, name)())
        h, w = img.shape
        cy, cx = h // patch_size, w // patch_size
        cells = cy * cx
        rng = np.random.default_rng(seed + i)
        chosen = sorted(rng.choice(cells, size=min(patches_per_image, cells),
                                   replace=False))
        for cid in chosen:
            r, c = divmod(int(cid), cx)
            patches.append(img[r * patch_size:(r + 1) * patch_size,
                               c * patch_size:(c + 1) * patch_size])
    return patches


def load_shepp_logan(size=128):
    """Classic CS phantom, bundled in skimage (amendment B3)."""
    from skimage import data, transform
    img = _to_gray01(data.shepp_logan_phantom())
    return transform.resize(img, (size, size), anti_aliasing=True).astype(np.float64)
