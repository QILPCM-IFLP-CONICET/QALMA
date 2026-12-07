"""Integration of TensorFlow SVD into qalma/qutip_tools/tools.py.

Replace the scipy.linalg.svd import and calls with TensorFlow-aware
versions.
"""

from qutip import Qobj as _Qobj

from .tf_svd_decomposition import TENSORFLOW_AVAILABLE, SVDBackend, svd

# In qalma/qutip_tools/tools.py, replace:
# from scipy.linalg import svd

# With:

__all__ = ["configure_tf_svd", "schmidt_dec_rest_last_qutip_operator_optimized"]


def schmidt_dec_rest_last_qutip_operator_optimized(
    operator,
    tol: float = 1e-10,
    use_tensorflow: bool = True,
):
    """Retrieve the Schmidt decomposition with optional TensorFlow acceleration.

    Example
    -------
    >>> from qalma.qutip_tools.tools import schmidt_dec_rest_last_qutip_operator_optimized
    >>>
    >>> # Automatically uses TensorFlow if available and GPU is present
    >>> ops_rest, ops_last = schmidt_dec_rest_last_qutip_operator_optimized(
    ...     operator, use_tensorflow=True
    ... )
    >>>
    >>> # Force CPU computation
    >>> with SVDBackend('scipy'):
    ...     ops_rest, ops_last = schmidt_dec_rest_last_qutip_operator_optimized(operator)
    """
    from qalma.qutip_tools.tools import reshape_qutip_data

    # Set backend preference
    if use_tensorflow and TENSORFLOW_AVAILABLE:
        backend_ctx = SVDBackend("tf")
    else:
        backend_ctx = SVDBackend("scipy")

    with backend_ctx:
        # Original implementation - now uses TensorFlow internally
        dims = operator.dims[0]
        if len(dims) < 2:
            return ([operator],)

        data = operator.data
        dim_2 = dims[-1]
        dim_1 = int(data.shape[0] / dim_2)
        dims_1 = [dims[:-1], dims[:-1]]
        dims_2 = [[dim_2], [dim_2]]

        # This now uses TensorFlow if backend is set to 'tf'
        u_mat, s_mat, vh_mat = svd(
            reshape_qutip_data(data, dims, -1), full_matrices=False, overwrite_a=True
        )
        assert u_mat is not None and vh_mat is not None
        ops_1 = [
            _Qobj(
                (s * u_mat[:, i].reshape(dim_1, dim_1)),
                dims=dims_1,
                copy=False,
            )
            for i, s in enumerate(s_mat)
            if s > tol
        ]
        ops_2 = [
            _Qobj((vh_mat_row.reshape(dim_2, dim_2)), dims=dims_2, copy=False)
            for vh_mat_row, s in zip(vh_mat, s_mat)
            if s > tol
        ]

        return ops_1, ops_2


# Configuration helper
def configure_tf_svd(enabled: bool = True, device: str = "auto"):
    """Configure TensorFlow SVD usage globally.

    Parameters
    ----------
    enabled : bool
        Enable TensorFlow SVD if available
    device : str
        Device preference: 'gpu', 'cpu', or 'auto'

    """
    if not enabled or not TENSORFLOW_AVAILABLE:
        SVDBackend.set_backend("scipy")
        return

    if device == "auto":
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            SVDBackend.set_backend("tf")
            print(f"TensorFlow SVD enabled on GPU: {gpus[0].name}")
        else:
            SVDBackend.set_backend("tf")
            print("TensorFlow SVD enabled on CPU")
    elif device == "gpu":
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            print("Warning: GPU requested but not available, falling back to CPU")
        SVDBackend.set_backend("tf")
    elif device == "cpu":
        SVDBackend.set_backend("tf")
