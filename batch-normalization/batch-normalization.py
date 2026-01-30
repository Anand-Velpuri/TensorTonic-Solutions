import numpy as np

def batch_norm_forward(x, gamma, beta, eps=1e-5):
    """
    Forward-only BatchNorm for (N,D) or (N,C,H,W).
    """
    x = np.array(x)
    n = x.shape[0]
    if x.ndim == 2:        # (N, D)
        axis = 0
        reshape = (1, -1)
    elif x.ndim == 4:      # (N, C, H, W)
        axis = (0, 2, 3)
        reshape = (1, -1, 1, 1)

    mean = x.mean(axis=axis, keepdims=True)
    var  = ((x - mean) ** 2).mean(axis=axis, keepdims=True)
    x_hat = (x - mean) / np.sqrt(var + eps)
    return gamma.reshape(reshape) * x_hat + beta.reshape(reshape)