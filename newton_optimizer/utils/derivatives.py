"""Numerical derivative computation utilities"""

import numpy as np


def numerical_gradient(func, x, eps=1e-8, method='central'):
    """
    Compute numerical gradient using finite differences

    Parameters
    ----------
    func : callable
        Objective function f(x) that returns a scalar
    x : ndarray
        Point at which to evaluate gradient
    eps : float, optional
        Step size for finite differences (default: 1e-8)
    method : str, optional
        'forward' or 'central' difference (default: 'central')

    Returns
    -------
    grad : ndarray
        Gradient vector ∇f(x)
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    grad = np.zeros(n)

    if method == 'central':
        # Central difference: [f(x+h) - f(x-h)] / (2h)
        for i in range(n):
            x_plus = x.copy()
            x_minus = x.copy()
            x_plus[i] += eps
            x_minus[i] -= eps
            grad[i] = (func(x_plus) - func(x_minus)) / (2 * eps)
    elif method == 'forward':
        # Forward difference: [f(x+h) - f(x)] / h
        f_x = func(x)
        for i in range(n):
            x_plus = x.copy()
            x_plus[i] += eps
            grad[i] = (func(x_plus) - f_x) / eps
    else:
        raise ValueError(f"Unknown method: {method}. Use 'central' or 'forward'")

    return grad


def numerical_hessian(func, x, eps=1e-5, method='central'):
    """
    Compute numerical Hessian matrix using finite differences

    Parameters
    ----------
    func : callable
        Objective function f(x) that returns a scalar
    x : ndarray
        Point at which to evaluate Hessian
    eps : float, optional
        Step size for finite differences (default: 1e-5)
    method : str, optional
        'central' difference method (default: 'central')

    Returns
    -------
    hess : ndarray
        Hessian matrix H(x) of shape (n, n)
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    hess = np.zeros((n, n))

    if method == 'central':
        # Central difference for second derivatives
        # H_ij = [f(x+h_i+h_j) - f(x+h_i-h_j) - f(x-h_i+h_j) + f(x-h_i-h_j)] / (4*h^2)
        for i in range(n):
            for j in range(i, n):
                if i == j:
                    # Diagonal: [f(x+h) - 2f(x) + f(x-h)] / h^2
                    x_plus = x.copy()
                    x_minus = x.copy()
                    x_plus[i] += eps
                    x_minus[i] -= eps
                    hess[i, i] = (func(x_plus) - 2*func(x) + func(x_minus)) / (eps**2)
                else:
                    # Off-diagonal
                    x_pp = x.copy()  # +i, +j
                    x_pm = x.copy()  # +i, -j
                    x_mp = x.copy()  # -i, +j
                    x_mm = x.copy()  # -i, -j

                    x_pp[i] += eps
                    x_pp[j] += eps

                    x_pm[i] += eps
                    x_pm[j] -= eps

                    x_mp[i] -= eps
                    x_mp[j] += eps

                    x_mm[i] -= eps
                    x_mm[j] -= eps

                    hess[i, j] = (func(x_pp) - func(x_pm) - func(x_mp) + func(x_mm)) / (4 * eps**2)
                    hess[j, i] = hess[i, j]  # Symmetric
    else:
        raise ValueError(f"Unknown method: {method}. Use 'central'")

    return hess


def numerical_jacobian(func, x, eps=1e-8, method='central'):
    """
    Compute numerical Jacobian for vector-valued functions

    Parameters
    ----------
    func : callable
        Vector-valued function f(x) that returns array of shape (m,)
    x : ndarray
        Point at which to evaluate Jacobian, shape (n,)
    eps : float, optional
        Step size for finite differences (default: 1e-8)
    method : str, optional
        'central' or 'forward' difference (default: 'central')

    Returns
    -------
    jac : ndarray
        Jacobian matrix J(x) of shape (m, n)
    """
    x = np.asarray(x, dtype=float)
    n = len(x)

    # Evaluate function to get output dimension
    f_x = func(x)
    m = len(f_x)

    jac = np.zeros((m, n))

    if method == 'central':
        for j in range(n):
            x_plus = x.copy()
            x_minus = x.copy()
            x_plus[j] += eps
            x_minus[j] -= eps
            jac[:, j] = (func(x_plus) - func(x_minus)) / (2 * eps)
    elif method == 'forward':
        for j in range(n):
            x_plus = x.copy()
            x_plus[j] += eps
            jac[:, j] = (func(x_plus) - f_x) / eps
    else:
        raise ValueError(f"Unknown method: {method}")

    return jac
