"""Standard Newton method implementation"""

import numpy as np
from ..utils.derivatives import numerical_gradient, numerical_hessian
from ..utils.convergence import check_convergence, check_nan_inf
from ..utils.regularization import regularize_hessian
from .line_search import backtracking_line_search
from .result import OptimizationResult


def newton_method(func, x0, jac=None, hess=None, options=None):
    """
    Standard Newton method for unconstrained optimization

    Minimizes f(x) using the iteration:
    x_{k+1} = x_k - alpha * H(x_k)^{-1} * grad(x_k)

    where H is the Hessian matrix and alpha is the step size from line search.

    Parameters
    ----------
    func : callable
        Objective function f(x) to minimize
    x0 : ndarray
        Initial guess
    jac : callable, optional
        Gradient function grad(x). If None, numerical gradient is used.
    hess : callable, optional
        Hessian function hess(x). If None, numerical Hessian is used.
    options : dict, optional
        Optimization options:
        - max_iter : int (default: 100)
        - tol_grad : float (default: 1e-6)
        - tol_step : float (default: 1e-8)
        - tol_func : float (default: 1e-10)
        - line_search : bool (default: True)
        - alpha_init : float (default: 1.0)
        - regularization : float (default: 1e-8)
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
    line_search = options.get('line_search', True)
    alpha_init = options.get('alpha_init', 1.0)
    regularization = options.get('regularization', 1e-8)

    # Initialize
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)

    # Counters
    nfev = 0
    njev = 0
    nhev = 0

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
        nfev += 2 * n  # Finite difference requires 2n evaluations (central diff)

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
                nfev=nfev, njev=njev, nhev=nhev, history=history
            )

        # Check convergence
        converged, conv_message = check_convergence(x, x_old, f, f_old, grad, options)
        if converged:
            if verbose > 0:
                print(f"\n{conv_message}")
            return OptimizationResult(
                x=x, fun=f, grad=grad, success=True,
                message=conv_message, nit=iteration,
                nfev=nfev, njev=njev, nhev=nhev, history=history
            )

        # Compute Hessian
        if hess is not None:
            H = hess(x)
            nhev += 1
        else:
            H = numerical_hessian(func, x)
            nfev += (n + 1) * (n + 2) // 2  # Approximate count for central difference

        # Regularize Hessian
        H_reg = regularize_hessian(H, regularization)

        # Solve for Newton direction: H * d = -grad
        try:
            direction = np.linalg.solve(H_reg, -grad)
        except np.linalg.LinAlgError:
            return OptimizationResult(
                x=x, fun=f, grad=grad, success=False,
                message="Singular Hessian matrix", nit=iteration,
                nfev=nfev, njev=njev, nhev=nhev, history=history
            )

        # Line search
        if line_search:
            alpha, f_new = backtracking_line_search(
                func, x, direction, grad, f, alpha_init=alpha_init
            )
            nfev += backtracking_line_search.__code__.co_code.count(func.__code__.co_code)  # Approximate
        else:
            alpha = alpha_init
            f_new = func(x + alpha * direction)
            nfev += 1

        # Update
        x_old = x.copy()
        f_old = f

        x = x + alpha * direction
        f = f_new

        # Compute new gradient
        if jac is not None:
            grad = jac(x)
            njev += 1
        else:
            grad = numerical_gradient(func, x)
            nfev += 2 * n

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
        nfev=nfev, njev=njev, nhev=nhev, history=history
    )
