"""Regularization utilities for Hessian matrices"""

import numpy as np


def regularize_hessian(hess, regularization=1e-8, method='diagonal'):
    """
    Regularize Hessian matrix to ensure positive definiteness

    Parameters
    ----------
    hess : ndarray
        Hessian matrix of shape (n, n)
    regularization : float, optional
        Regularization parameter (default: 1e-8)
    method : str, optional
        Regularization method: 'diagonal', 'eigenvalue' (default: 'diagonal')

    Returns
    -------
    hess_reg : ndarray
        Regularized Hessian matrix
    """
    hess = np.asarray(hess)

    if method == 'diagonal':
        # Add small value to diagonal
        n = hess.shape[0]
        hess_reg = hess + regularization * np.eye(n)

    elif method == 'eigenvalue':
        # Ensure all eigenvalues are positive
        eigenvalues, eigenvectors = np.linalg.eigh(hess)
        min_eig = np.min(eigenvalues)

        if min_eig < regularization:
            # Shift eigenvalues to be at least regularization
            eigenvalues = np.maximum(eigenvalues, regularization)
            hess_reg = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        else:
            hess_reg = hess

    else:
        raise ValueError(f"Unknown regularization method: {method}")

    return hess_reg


def is_positive_definite(matrix, tol=1e-10):
    """
    Check if a matrix is positive definite

    Parameters
    ----------
    matrix : ndarray
        Square matrix to check
    tol : float, optional
        Tolerance for eigenvalue positivity (default: 1e-10)

    Returns
    -------
    is_pd : bool
        True if matrix is positive definite
    """
    try:
        # Try Cholesky decomposition
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        # Cholesky failed, check eigenvalues
        eigenvalues = np.linalg.eigvalsh(matrix)
        return np.all(eigenvalues > tol)
