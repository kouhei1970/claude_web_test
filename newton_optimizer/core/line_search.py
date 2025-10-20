"""Line search algorithms"""

import numpy as np


def backtracking_line_search(func, x, direction, grad, f_current,
                             alpha_init=1.0, rho=0.5, c=1e-4, max_iter=50):
    """
    Backtracking line search with Armijo condition

    Finds step size alpha such that:
    f(x + alpha*d) <= f(x) + c*alpha*grad^T*d

    Parameters
    ----------
    func : callable
        Objective function
    x : ndarray
        Current point
    direction : ndarray
        Search direction
    grad : ndarray
        Gradient at current point
    f_current : float
        Function value at current point
    alpha_init : float, optional
        Initial step size (default: 1.0)
    rho : float, optional
        Backtracking parameter (default: 0.5)
    c : float, optional
        Armijo condition parameter (default: 1e-4)
    max_iter : int, optional
        Maximum number of backtracking steps (default: 50)

    Returns
    -------
    alpha : float
        Step size
    f_new : float
        Function value at x + alpha*direction
    """
    alpha = alpha_init
    directional_derivative = np.dot(grad, direction)

    # If direction is not a descent direction, return small step
    if directional_derivative > 0:
        return 0.0, f_current

    for _ in range(max_iter):
        x_new = x + alpha * direction
        f_new = func(x_new)

        # Armijo condition
        if f_new <= f_current + c * alpha * directional_derivative:
            return alpha, f_new

        # Backtrack
        alpha *= rho

    # Return last alpha even if condition not satisfied
    return alpha, func(x + alpha * direction)


def strong_wolfe_line_search(func, grad_func, x, direction, grad, f_current,
                             alpha_init=1.0, c1=1e-4, c2=0.9, max_iter=20):
    """
    Line search satisfying strong Wolfe conditions

    Finds step size alpha such that:
    1. Armijo: f(x + alpha*d) <= f(x) + c1*alpha*grad^T*d
    2. Curvature: |grad(x + alpha*d)^T*d| <= c2*|grad^T*d|

    Parameters
    ----------
    func : callable
        Objective function
    grad_func : callable
        Gradient function
    x : ndarray
        Current point
    direction : ndarray
        Search direction
    grad : ndarray
        Gradient at current point
    f_current : float
        Function value at current point
    alpha_init : float, optional
        Initial step size (default: 1.0)
    c1 : float, optional
        Armijo condition parameter (default: 1e-4)
    c2 : float, optional
        Curvature condition parameter (default: 0.9)
    max_iter : int, optional
        Maximum number of iterations (default: 20)

    Returns
    -------
    alpha : float
        Step size
    f_new : float
        Function value at x + alpha*direction
    """
    alpha = alpha_init
    directional_derivative = np.dot(grad, direction)

    if directional_derivative > 0:
        return 0.0, f_current

    alpha_low = 0.0
    alpha_high = None

    for i in range(max_iter):
        x_new = x + alpha * direction
        f_new = func(x_new)

        # Check Armijo condition
        if f_new > f_current + c1 * alpha * directional_derivative:
            alpha_high = alpha
            alpha = 0.5 * (alpha_low + alpha_high)
            continue

        # Check curvature condition
        grad_new = grad_func(x_new)
        directional_derivative_new = np.dot(grad_new, direction)

        if abs(directional_derivative_new) <= c2 * abs(directional_derivative):
            # Both conditions satisfied
            return alpha, f_new

        if directional_derivative_new >= 0:
            alpha_high = alpha
        else:
            alpha_low = alpha

        if alpha_high is not None:
            alpha = 0.5 * (alpha_low + alpha_high)
        else:
            alpha = 2.0 * alpha

    # Return last alpha
    return alpha, func(x + alpha * direction)


def constant_step(func, x, direction, alpha=1.0):
    """
    Constant step size (no line search)

    Parameters
    ----------
    func : callable
        Objective function
    x : ndarray
        Current point
    direction : ndarray
        Search direction
    alpha : float, optional
        Step size (default: 1.0)

    Returns
    -------
    alpha : float
        Step size
    f_new : float
        Function value at x + alpha*direction
    """
    x_new = x + alpha * direction
    f_new = func(x_new)
    return alpha, f_new
