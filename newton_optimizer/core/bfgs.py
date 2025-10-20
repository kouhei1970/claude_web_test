"""BFGS quasi-Newton method implementation"""

import numpy as np
from ..utils.derivatives import numerical_gradient
from ..utils.convergence import check_convergence, check_nan_inf
from .line_search import backtracking_line_search, strong_wolfe_line_search
from .result import OptimizationResult


def bfgs_method(func, x0, jac=None, options=None):
    """
    BFGS quasi-Newton method for unconstrained optimization

    Approximates the Hessian using gradient information:
    B_{k+1} = B_k + (y*y^T)/(y^T*s) - (B_k*s*s^T*B_k)/(s^T*B_k*s)

    where s = x_{k+1} - x_k and y = grad_{k+1} - grad_k

    Parameters
    ----------
    func : callable
        Objective function f(x) to minimize
    x0 : ndarray
        Initial guess
    jac : callable, optional
        Gradient function grad(x). If None, numerical gradient is used.
    options : dict, optional
        Optimization options:
        - max_iter : int (default: 100)
        - tol_grad : float (default: 1e-6)
        - tol_step : float (default: 1e-8)
        - tol_func : float (default: 1e-10)
        - line_search : str (default: 'wolfe') - 'wolfe' or 'backtracking'
        - alpha_init : float (default: 1.0)
        - verbose : int (default: 0)
        - callback : callable (default: None)
        - store_history : bool (default: False)

    Returns
    -------
    result : OptimizationResult
        Optimization result object
    """
    # Set default options
    if options is None:
        options = {}

    max_iter = options.get('max_iter', 100)
    verbose = options.get('verbose', 0)
    callback = options.get('callback', None)
    store_history = options.get('store_history', False)
    line_search_method = options.get('line_search', 'wolfe')
    alpha_init = options.get('alpha_init', 1.0)

    # Initialize
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)

    # Initialize Hessian approximation as identity
    B = np.eye(n)

    # Counters
    nfev = 0
    njev = 0

    # History
    history = {
        'x': [],
        'f': [],
        'grad_norm': [],
        'step_size': []
    } if store_history else None

    # Compute initial values
    f = func(x)
    nfev += 1

    if jac is not None:
        grad = jac(x)
        njev += 1
    else:
        grad = numerical_gradient(func, x)
        nfev += 2 * n

    if verbose > 0:
        print(f"{'Iter':<6} {'f(x)':<14} {'||grad||':<12} {'alpha':<10}")
        print(f"{0:<6} {f:<14.6e} {np.linalg.norm(grad):<12.6e} {'---':<10}")

    # Main iteration
    x_old = None
    f_old = None

    for iteration in range(max_iter):
        # Check for NaN/Inf
        has_nan_inf, nan_message = check_nan_inf(x, f, grad)
        if has_nan_inf:
            return OptimizationResult(
                x=x, fun=f, grad=grad, success=False,
                message=nan_message, nit=iteration,
                nfev=nfev, njev=njev, nhev=0, history=history
            )

        # Check convergence
        converged, conv_message = check_convergence(x, x_old, f, f_old, grad, options)
        if converged:
            if verbose > 0:
                print(f"\n{conv_message}")
            return OptimizationResult(
                x=x, fun=f, grad=grad, success=True,
                message=conv_message, nit=iteration,
                nfev=nfev, njev=njev, nhev=0, history=history
            )

        # Compute search direction: d = -B^{-1} * grad
        try:
            direction = -np.linalg.solve(B, grad)
        except np.linalg.LinAlgError:
            # If B is singular, use negative gradient
            direction = -grad

        # Line search
        grad_func = jac if jac is not None else lambda x_val: numerical_gradient(func, x_val)

        if line_search_method == 'wolfe':
            alpha, f_new = strong_wolfe_line_search(
                func, grad_func, x, direction, grad, f, alpha_init=alpha_init
            )
        else:  # backtracking
            alpha, f_new = backtracking_line_search(
                func, x, direction, grad, f, alpha_init=alpha_init
            )

        # Approximate function evaluations in line search
        nfev += 10  # Rough estimate

        # Update position
        x_new = x + alpha * direction
        f_new_actual = func(x_new)
        nfev += 1

        # Compute new gradient
        if jac is not None:
            grad_new = jac(x_new)
            njev += 1
        else:
            grad_new = numerical_gradient(func, x_new)
            nfev += 2 * n

        # BFGS update
        s = x_new - x
        y = grad_new - grad

        # Check for valid update (y^T s > 0)
        ys = np.dot(y, s)
        if ys > 1e-10:
            # BFGS formula
            Bs = B @ s
            sBs = np.dot(s, Bs)

            B = B + np.outer(y, y) / ys - np.outer(Bs, Bs) / sBs
        # else: skip update if condition not satisfied

        # Update for next iteration
        x_old = x.copy()
        f_old = f

        x = x_new
        f = f_new_actual
        grad = grad_new

        # Store history
        if store_history:
            history['x'].append(x.copy())
            history['f'].append(f)
            history['grad_norm'].append(np.linalg.norm(grad))
            history['step_size'].append(alpha)

        # Callback
        if callback is not None:
            callback(x)

        # Verbose output
        if verbose > 0:
            print(f"{iteration+1:<6} {f:<14.6e} {np.linalg.norm(grad):<12.6e} {alpha:<10.4e}")

    # Max iterations reached
    message = f"Maximum iterations ({max_iter}) reached"
    if verbose > 0:
        print(f"\n{message}")

    return OptimizationResult(
        x=x, fun=f, grad=grad, success=False,
        message=message, nit=max_iter,
        nfev=nfev, njev=njev, nhev=0, history=history
    )


def lbfgs_method(func, x0, jac=None, options=None):
    """
    L-BFGS (Limited-memory BFGS) method for large-scale optimization

    Uses limited memory to approximate the inverse Hessian,
    storing only the last m vector pairs (s, y).

    Parameters
    ----------
    func : callable
        Objective function f(x) to minimize
    x0 : ndarray
        Initial guess
    jac : callable, optional
        Gradient function grad(x). If None, numerical gradient is used.
    options : dict, optional
        Optimization options (same as BFGS, plus):
        - m : int (default: 10) - Number of vector pairs to store

    Returns
    -------
    result : OptimizationResult
        Optimization result object
    """
    # Set default options
    if options is None:
        options = {}

    max_iter = options.get('max_iter', 100)
    m = options.get('m', 10)  # Memory size
    verbose = options.get('verbose', 0)
    callback = options.get('callback', None)
    store_history = options.get('store_history', False)
    alpha_init = options.get('alpha_init', 1.0)

    # Initialize
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)

    # Storage for vector pairs
    s_list = []
    y_list = []
    rho_list = []

    # Counters
    nfev = 0
    njev = 0

    # History
    history = {
        'x': [],
        'f': [],
        'grad_norm': [],
        'step_size': []
    } if store_history else None

    # Compute initial values
    f = func(x)
    nfev += 1

    if jac is not None:
        grad = jac(x)
        njev += 1
    else:
        grad = numerical_gradient(func, x)
        nfev += 2 * n

    if verbose > 0:
        print(f"{'Iter':<6} {'f(x)':<14} {'||grad||':<12} {'alpha':<10}")
        print(f"{0:<6} {f:<14.6e} {np.linalg.norm(grad):<12.6e} {'---':<10}")

    # Main iteration
    x_old = None
    f_old = None

    for iteration in range(max_iter):
        # Check for NaN/Inf
        has_nan_inf, nan_message = check_nan_inf(x, f, grad)
        if has_nan_inf:
            return OptimizationResult(
                x=x, fun=f, grad=grad, success=False,
                message=nan_message, nit=iteration,
                nfev=nfev, njev=njev, nhev=0, history=history
            )

        # Check convergence
        converged, conv_message = check_convergence(x, x_old, f, f_old, grad, options)
        if converged:
            if verbose > 0:
                print(f"\n{conv_message}")
            return OptimizationResult(
                x=x, fun=f, grad=grad, success=True,
                message=conv_message, nit=iteration,
                nfev=nfev, njev=njev, nhev=0, history=history
            )

        # Compute search direction using two-loop recursion
        q = grad.copy()
        alpha_list = []

        # First loop (backward)
        for s, y, rho in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            alpha_i = rho * np.dot(s, q)
            alpha_list.append(alpha_i)
            q = q - alpha_i * y

        # Initial Hessian approximation (scalar)
        if len(y_list) > 0:
            gamma = np.dot(s_list[-1], y_list[-1]) / np.dot(y_list[-1], y_list[-1])
            r = gamma * q
        else:
            r = q

        # Second loop (forward)
        for s, y, rho, alpha_i in zip(s_list, y_list, rho_list, reversed(alpha_list)):
            beta = rho * np.dot(y, r)
            r = r + s * (alpha_i - beta)

        direction = -r

        # Line search
        alpha, f_new = backtracking_line_search(
            func, x, direction, grad, f, alpha_init=alpha_init
        )
        nfev += 10  # Rough estimate

        # Update position
        x_new = x + alpha * direction
        f_new_actual = func(x_new)
        nfev += 1

        # Compute new gradient
        if jac is not None:
            grad_new = jac(x_new)
            njev += 1
        else:
            grad_new = numerical_gradient(func, x_new)
            nfev += 2 * n

        # Store vector pairs
        s = x_new - x
        y = grad_new - grad
        ys = np.dot(y, s)

        if ys > 1e-10:
            if len(s_list) >= m:
                # Remove oldest pair
                s_list.pop(0)
                y_list.pop(0)
                rho_list.pop(0)

            s_list.append(s.copy())
            y_list.append(y.copy())
            rho_list.append(1.0 / ys)

        # Update for next iteration
        x_old = x.copy()
        f_old = f

        x = x_new
        f = f_new_actual
        grad = grad_new

        # Store history
        if store_history:
            history['x'].append(x.copy())
            history['f'].append(f)
            history['grad_norm'].append(np.linalg.norm(grad))
            history['step_size'].append(alpha)

        # Callback
        if callback is not None:
            callback(x)

        # Verbose output
        if verbose > 0:
            print(f"{iteration+1:<6} {f:<14.6e} {np.linalg.norm(grad):<12.6e} {alpha:<10.4e}")

    # Max iterations reached
    message = f"Maximum iterations ({max_iter}) reached"
    if verbose > 0:
        print(f"\n{message}")

    return OptimizationResult(
        x=x, fun=f, grad=grad, success=False,
        message=message, nit=max_iter,
        nfev=nfev, njev=njev, nhev=0, history=history
    )
