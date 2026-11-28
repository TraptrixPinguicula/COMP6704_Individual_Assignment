"""Linear operators for compressed-sensing experiments.

Convention (design §3.1):
    u = Psi^T x       image = synthesis(coeffs)       Psi^T: coeffs -> image
    y = Phi u + eps   measurements in sensing domain  Phi:   image -> measurements
    A = Phi o Psi^T                                    A:     coeffs -> measurements

Every operator exposes .matvec(x) and .rmatvec(y) (the exact adjoint) plus
.shape.  Dense numpy matrices are wrapped in DenseOp.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import fft
import pywt

# periodization mode supports levels beyond pywt's conservative filter-length
# heuristic; the warning is expected noise for our (64/128)-sized images.
warnings.filterwarnings("ignore", message=".*Level value of .* is too high.*")

__all__ = [
    "Operator", "DenseOp", "as_operator", "SynthesisDCT2D", "SynthesisWavelet2D",
    "PartialDCTOp", "CompositeOp", "MaskedOp", "variable_density_mask",
    "estimate_L", "adjoint_error",
]


class Operator:
    """Minimal linear-operator protocol."""

    def __init__(self, shape, matvec, rmatvec, name="op"):
        self.shape = tuple(int(s) for s in shape)
        self._matvec = matvec
        self._rmatvec = rmatvec
        self.name = name

    def matvec(self, x):
        return np.asarray(self._matvec(np.asarray(x)), dtype=np.float64)

    def rmatvec(self, y):
        return np.asarray(self._rmatvec(np.asarray(y)), dtype=np.float64)

    def __repr__(self):
        return f"{type(self).__name__}(shape={self.shape}, name={self.name})"


class DenseOp(Operator):
    """Dense matrix operator (float64)."""

    def __init__(self, A, name="dense"):
        self.A = np.asarray(A, dtype=np.float64)
        super().__init__(self.A.shape, lambda x: self.A @ x, lambda y: self.A.T @ y, name)


def as_operator(A):
    """Wrap a dense ndarray, or return an existing Operator unchanged."""
    if isinstance(A, Operator):
        return A
    if isinstance(A, np.ndarray):
        return DenseOp(A)
    raise TypeError(f"cannot convert {type(A)} to operator")


class SynthesisDCT2D(Operator):
    """Orthonormal 2D DCT synthesis: matvec = coeffs -> image (idctn),
    rmatvec = image -> coeffs (dctn).  For an orthonormal basis the adjoint
    of synthesis is the analysis transform."""

    def __init__(self, img_shape, name="dct2d"):
        h, w = int(img_shape[0]), int(img_shape[1])
        self.img_shape = (h, w)
        super().__init__(
            (h * w, h * w),
            lambda x: fft.idctn(np.asarray(x).reshape(h, w), norm="ortho").ravel(),
            lambda u: fft.dctn(np.asarray(u).reshape(h, w), norm="ortho").ravel(),
            name,
        )


class SynthesisWavelet2D(Operator):
    """Orthonormal periodized 2D wavelet synthesis.

    Coefficients are represented as the flat array returned by
    pywt.coeffs_to_array; the padding entries are always zero and remain zero
    under soft-thresholding / momentum combinations, so the coefficient vector
    space is consistent.
    """

    def __init__(self, img_shape, wavelet="db4", level=4, name="wavelet2d"):
        h, w = int(img_shape[0]), int(img_shape[1])
        self.img_shape = (h, w)
        self.wavelet = pywt.Wavelet(wavelet)
        self.level = int(level)
        probe = pywt.wavedec2(np.zeros((h, w)), self.wavelet,
                              mode="periodization", level=self.level)
        arr, self._slices = pywt.coeffs_to_array(probe)
        self.arr_shape = arr.shape

        def matvec(x):
            a = np.asarray(x).reshape(self.arr_shape)
            c = pywt.array_to_coeffs(a, self._slices, output_format="wavedec2")
            return pywt.waverec2(c, self.wavelet, mode="periodization").ravel()

        def rmatvec(u):
            c = pywt.wavedec2(np.asarray(u).reshape(h, w), self.wavelet,
                              mode="periodization", level=self.level)
            a, _ = pywt.coeffs_to_array(c)
            return a.ravel()

        super().__init__((arr.size, arr.size), matvec, rmatvec, name)


class PartialDCTOp(Operator):
    """Variable-density partial 2D DCT measurement on the image domain:
    Phi u = dctn(u)[mask]; Phi^T y = idctn(spread(y, mask))."""

    def __init__(self, img_shape, mask, name="partial_dct"):
        h, w = int(img_shape[0]), int(img_shape[1])
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (h, w):
            raise ValueError(f"mask shape {mask.shape} != {(h, w)}")
        self.mask = mask
        self.idx = np.flatnonzero(mask.ravel())

        def matvec(u):
            d = fft.dctn(np.asarray(u).reshape(h, w), norm="ortho")
            return d.ravel()[self.idx]

        def rmatvec(y):
            d = np.zeros((h, w))
            d.ravel()[self.idx] = y
            return fft.idctn(d, norm="ortho").ravel()

        super().__init__((self.idx.size, h * w), matvec, rmatvec, name)


class CompositeOp(Operator):
    """A = Phi o Psi^T:  matvec(x) = Phi(Psi^T x),  rmatvec(y) = Psi(Phi^T y)."""

    def __init__(self, phi, psi_T):
        phi = as_operator(phi)
        psi_T = as_operator(psi_T)
        if phi.shape[1] != psi_T.shape[0]:
            raise ValueError(f"phi input dim {phi.shape[1]} != psi_T output dim {psi_T.shape[0]}")
        self.phi = phi
        self.psi_T = psi_T
        super().__init__(
            (phi.shape[0], psi_T.shape[1]),
            lambda x: phi.matvec(psi_T.matvec(x)),
            lambda y: psi_T.rmatvec(phi.rmatvec(y)),
            f"{phi.name}∘{psi_T.name}",
        )


class MaskedOp(Operator):
    """B = A diag(mask): support-restricted operator used for debiasing
    (min ||A_S v - y|| over the support S with LSQR for transform operators)."""

    def __init__(self, A, mask, name="masked"):
        A = as_operator(A)
        self.A = A
        self.mask = np.asarray(mask, dtype=bool)
        super().__init__(
            A.shape,
            lambda v: A.matvec(v * self.mask),
            lambda w: self.mask * A.rmatvec(w),
            name,
        )


def variable_density_mask(img_shape, m, seed):
    """Low-frequency block + uniform random sampling of the remaining DCT
    coefficients (design §5.3): keep the r x r block at the DC corner with
    r = floor(sqrt(0.5 m)), sample the rest uniformly without replacement."""
    h, w = int(img_shape[0]), int(img_shape[1])
    n = h * w
    m = int(np.clip(m, 1, n))
    mask = np.zeros((h, w), dtype=bool)
    r = int(np.floor(np.sqrt(0.5 * m)))
    if r * r >= m:
        yy, xx = np.mgrid[0:h, 0:w]
        order = np.argsort((xx * xx + yy * yy).ravel(), kind="stable")[:m]
        mask.ravel()[order] = True
        return mask
    mask[:r, :r] = True
    remaining = m - r * r
    rng = np.random.default_rng(seed)
    free = np.flatnonzero(~mask.ravel())
    idx = rng.choice(free, size=remaining, replace=False)
    mask.ravel()[idx] = True
    return mask


def estimate_L(op, n_iter=100, seed=0):
    """Estimate ||A||_2^2 via power iteration on A^T A."""
    op = as_operator(op)
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(op.shape[1])
    v /= np.linalg.norm(v)
    sigma2 = 0.0
    for _ in range(int(n_iter)):
        w = op.rmatvec(op.matvec(v))
        sigma2 = float(v @ w)
        nw = np.linalg.norm(w)
        if nw < 1e-300:
            break
        v = w / nw
    return float(sigma2)


def adjoint_error(op, seed=0):
    """|⟨Ax,y⟩ - ⟨x,A^T y⟩| / (||Ax|| ||y||) for random x, y (should be < 1e-10)."""
    op = as_operator(op)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(op.shape[1])
    y = rng.standard_normal(op.shape[0])
    ax = op.matvec(x)
    aty = op.rmatvec(y)
    return abs(float(x @ aty) - float(y @ ax)) / (np.linalg.norm(ax) * np.linalg.norm(y) + 1e-300)
