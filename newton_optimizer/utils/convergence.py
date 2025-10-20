"""Convergence checking utilities"""

import numpy as np


def check_convergence(x_new, x_old, f_new, f_old, grad, options):
    """
    Check convergence criteria for optimization

    Parameters
    ----------
    x_new : ndarray
        Current iterate
    x_old : ndarray
        Previous iterate
    f_new : float
        Current objective function value
    f_old : float
        Previous objective function value
    grad : ndarray
        Current gradient
    options : dict
        Optimization options containing tolerance values

    Returns
    -------
    converged : bool
        True if converged
    message : str
        Convergence message
    """
    tol_grad = options.get('tol_grad', 1e-6)
    tol_step = options.get('tol_step', 1e-8)
    tol_func = options.get('tol_func', 1e-10)

    # Check gradient norm
    grad_norm = np.linalg.norm(grad)
    if grad_norm < tol_grad:
        return True, f"Converged: gradient norm {grad_norm:.2e} < {tol_grad:.2e}"

    # Check step size
    if x_old is not None:
        step_norm = np.linalg.norm(x_new - x_old)
        if step_norm < tol_step:
            return True, f"Converged: step size {step_norm:.2e} < {tol_step:.2e}"

    # Check function value change
    if f_old is not None:
        func_change = abs(f_new - f_old)
        if func_change < tol_func:
            return True, f"Converged: function change {func_change:.2e} < {tol_func:.2e}"

    return False, "Not converged"


def check_nan_inf(x, f, grad, hess=None):
    """
    Check for NaN or Inf values in optimization variables

    Parameters
    ----------
    x : ndarray
        Current iterate
    f : float
        Objective function value
    grad : ndarray
        Gradient
    hess : ndarray, optional
        Hessian matrix

    Returns
    -------
    has_nan_inf : bool
        True if NaN or Inf detected
    message : str
        Error message
    """
    if np.any(np.isnan(x)) or np.any(np.isinf(x)):
        return True, "NaN or Inf detected in x"

    if np.isnan(f) or np.isinf(f):
        return True, "NaN or Inf detected in objective function"

    if np.any(np.isnan(grad)) or np.any(np.isinf(grad)):
        return True, "NaN or Inf detected in gradient"

    if hess is not None:
        if np.any(np.isnan(hess)) or np.any(np.isinf(hess)):
            return True, "NaN or Inf detected in Hessian"

    return False, ""
