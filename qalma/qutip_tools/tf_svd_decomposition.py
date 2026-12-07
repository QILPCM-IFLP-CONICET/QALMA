"""TensorFlow-accelerated SVD decomposition for quantum operators.

Provides drop-in replacements for scipy.linalg.svd that use TensorFlow's
GPU-accelerated SVD when available, with automatic fallback to NumPy.
"""

from typing import Optional, Tuple, Union

import numpy as np
from numpy import ndarray as _ndarray
from scipy.sparse import spmatrix

try:
    import tensorflow as tf

    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

__all__ = ["get_tf_device", "svd_auto", "svd_tensorflow", "svd", "SVDBackend"]


def get_tf_device() -> Optional[str]:
    """Detect and return available TensorFlow device.

    Returns
    -------
        str: '/GPU:0', '/CPU:0', or None if TensorFlow not available

    """
    if not TENSORFLOW_AVAILABLE:
        return None

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        return "/GPU:0"
    return "/CPU:0"


def svd_tensorflow(
    matrix: Union[_ndarray, spmatrix],
    full_matrices: bool = True,
    compute_uv: bool = True,
    overwrite_a: bool = False,
) -> Tuple[Optional[_ndarray], _ndarray, Optional[_ndarray]]:
    """TensorFlow-accelerated SVD decomposition.

    Equivalent to scipy.linalg.svd but uses TensorFlow for GPU acceleration.
    Falls back to scipy.linalg.svd if TensorFlow is unavailable.

    Parameters
    ----------
    matrix : ndarray or spmatrix
        Input matrix to decompose
    full_matrices : bool, default=True
        If True, U and Vh have full shapes. If False, shapes are (M, K) and (K, N)
        where K = min(M, N)
    compute_uv : bool, default=True
        If True, compute U and Vh. If False, return only singular values
    overwrite_a : bool, default=False
        If True, matrix contents may be overwritten (ignored with TensorFlow)

    Returns
    -------
    U : ndarray
        Left singular vectors, shape (M, M) or (M, K)
    s : ndarray
        Singular values in descending order, shape (K,)
    Vh : ndarray
        Right singular vectors (conjugate transpose), shape (N, N) or (K, N)

    """
    if not TENSORFLOW_AVAILABLE:
        from scipy.linalg import svd as scipy_svd

        return scipy_svd(matrix, full_matrices, compute_uv, overwrite_a)

    # Convert sparse to dense if needed
    if isinstance(matrix, spmatrix):
        matrix = matrix.toarray()

    # Ensure matrix is numpy array
    matrix = np.asarray(matrix, dtype=np.complex128)
    original_dtype = matrix.dtype

    device = get_tf_device()

    with tf.device(device):
        # Convert to TensorFlow tensor
        tf_matrix = tf.constant(matrix)

        # Perform SVD
        s, u, vh = tf.linalg.svd(
            tf_matrix, full_matrices=full_matrices, compute_uv=compute_uv
        )

        # Convert back to NumPy
        u_np = u.numpy() if compute_uv else None
        s_np = s.numpy()
        vh_np = vh.numpy() if compute_uv else None

    if not compute_uv:
        return None, s_np, None

    # Match scipy's output format (Vh in scipy is already conjugate transposed)
    # TensorFlow returns U, s, V^H directly
    if u_np is not None:
        u_np = u_np.astype(original_dtype)
    if vh_np is not None:
        vh_np = vh_np.astype(original_dtype)

    return (
        u_np,
        s_np.astype(original_dtype),
        vh_np,
    )


def svd_auto(
    matrix: Union[_ndarray, spmatrix],
    full_matrices: bool = True,
    compute_uv: bool = True,
    overwrite_a: bool = False,
    prefer_tf: bool = True,
) -> Tuple[Optional[_ndarray], _ndarray, Optional[_ndarray]]:
    """Automatic SVD selection: TensorFlow if available and preferred, else scipy.

    Parameters
    ----------
    matrix : ndarray or spmatrix
        Input matrix
    full_matrices : bool, default=True
        Full matrix shapes
    compute_uv : bool, default=True
        Compute U and Vh
    overwrite_a : bool, default=False
        Allow matrix overwriting
    prefer_tf : bool, default=True
        If True and TensorFlow available, use TensorFlow

    Returns
    -------
    U, s, Vh : ndarrays
        SVD components

    """
    if prefer_tf and TENSORFLOW_AVAILABLE:
        return svd_tensorflow(matrix, full_matrices, compute_uv, overwrite_a)
    else:
        from scipy.linalg import svd as scipy_svd

        return scipy_svd(matrix, full_matrices, compute_uv, overwrite_a)


class SVDBackend:
    """Context manager for selecting SVD backend."""

    _backend = "auto"  # 'tf', 'scipy', or 'auto'

    @classmethod
    def set_backend(cls, backend: str):
        """Set global SVD backend: 'tf', 'scipy', or 'auto'."""
        if backend not in ("tf", "scipy", "auto"):
            raise ValueError(f"Invalid backend: {backend}")
        cls._backend = backend

    @classmethod
    def get_backend(cls) -> str:
        """Get current SVD backend."""
        return cls._backend

    def __init__(self, backend: str):
        """Context manager to temporarily switch backend."""
        self.backend = backend
        self.old_backend = SVDBackend._backend

    def __enter__(self):
        """Enter into the context."""
        SVDBackend._backend = self.backend

    def __exit__(self, *args):
        """Exit from the context."""
        SVDBackend._backend = self.old_backend


def svd(
    matrix: Union[_ndarray, spmatrix],
    full_matrices: bool = True,
    compute_uv: bool = True,
    overwrite_a: bool = False,
) -> Tuple[Optional[_ndarray], _ndarray, Optional[_ndarray]]:
    """Smart SVD dispatcher using configured backend.

    Can be used as drop-in replacement for scipy.linalg.svd:

    >>> from scipy.linalg import svd as scipy_svd
    >>> u, s, vh = svd(matrix)  # Auto-selects best backend

    Parameters
    ----------
    matrix : ndarray or spmatrix
        Input matrix
    full_matrices : bool, default=True
        Full matrix shapes
    compute_uv : bool, default=True
        Compute U and Vh
    overwrite_a : bool, default=False
        Allow matrix overwriting

    Returns
    -------
    U, s, Vh : ndarrays
        SVD components

    """
    backend = SVDBackend.get_backend()

    if backend == "tf":
        return svd_tensorflow(matrix, full_matrices, compute_uv, overwrite_a)
    elif backend == "scipy":
        from scipy.linalg import svd as scipy_svd

        return scipy_svd(matrix, full_matrices, compute_uv, overwrite_a)
    else:  # 'auto'
        return svd_auto(matrix, full_matrices, compute_uv, overwrite_a)


# Benchmark utilities
def benchmark_svd(matrix_size: Tuple[int, int], num_runs: int = 5):
    """Benchmark SVD backends on given matrix size.

    Parameters
    ----------
    matrix_size : tuple
        (M, N) shape of random test matrix
    num_runs : int
        Number of runs to average

    """
    import time

    # Create random test matrix
    M, N = matrix_size
    matrix = np.random.randn(M, N) + 1j * np.random.randn(M, N)
    matrix = matrix.astype(np.complex128)

    results = {}

    # TensorFlow benchmark
    if TENSORFLOW_AVAILABLE:
        times = []
        for _ in range(num_runs):
            start = time.time()
            svd_tensorflow(matrix.copy())
            times.append(time.time() - start)
        results["tensorflow"] = {
            "mean": np.mean(times),
            "std": np.std(times),
            "times": times,
        }

    # SciPy benchmark
    from scipy.linalg import svd as scipy_svd

    times = []
    for _ in range(num_runs):
        start = time.time()
        scipy_svd(matrix.copy(), full_matrices=False, overwrite_a=True)
        times.append(time.time() - start)
    results["scipy"] = {"mean": np.mean(times), "std": np.std(times), "times": times}

    return results


def print_benchmark_results(results: dict):
    """Pretty print benchmark results."""
    print("\nSVD Backend Benchmark Results")
    print("=" * 50)

    for backend, stats in results.items():
        print(f"\n{backend.upper()}:")
        print(f"  Mean time: {stats['mean']*1000:.3f} ms")
        print(f"  Std dev:   {stats['std']*1000:.3f} ms")
        print(f"  Min time:  {min(stats['times'])*1000:.3f} ms")
        print(f"  Max time:  {max(stats['times'])*1000:.3f} ms")

    if "tensorflow" in results and "scipy" in results:
        speedup = results["scipy"]["mean"] / results["tensorflow"]["mean"]
        print(f"\nTensorFlow speedup: {speedup:.2f}x")


if __name__ == "__main__":
    # Example usage
    print(f"TensorFlow available: {TENSORFLOW_AVAILABLE}")
    if TENSORFLOW_AVAILABLE:
        print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")

    # Benchmark different matrix sizes
    for size in [(100, 100), (500, 500), (1000, 1000)]:
        print(f"\nBenchmarking {size} matrix...")
        results = benchmark_svd(size, num_runs=3)
        print_benchmark_results(results)
