import numpy as np

def G_to_cosine(G):
    """
    Computes cosine similarity between all pairs of conditions from a positive semi-definite second moment matrix G.

    Parameters:
        G (ndarray): K x K second moment matrix (assumed PSD).

    Returns:
        cosine_sim (ndarray): K x K cosine similarity matrix.
    """

    if G.ndim < 2 or G.shape[-1] != G.shape[-2]:
        raise ValueError("G must be square in its last two dims.")
    if np.isnan(G).any() or np.isinf(G).any():
        raise ValueError("G contains NaN or inf values")

    G = 0.5 * (G + np.swapaxes(G, -1, -2))  # Ensure symmetry
    diag = np.diagonal(G, axis1=-2, axis2=-1)  # (..., K)
    norm = np.sqrt(np.clip(diag[..., :, None] * diag[..., None, :], 0.0, None))
    cosine = G / norm
    cosine = np.clip(cosine, -1.0, 1.0)
    
    return cosine