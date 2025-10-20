"""Bounds-constrained BFGS (L-BFGS-B variant)"""

import numpy as np
from ..utils.derivatives import numerical_gradient
from ..utils.convergence import check_convergence, check_nan_inf
from ..constraints.bounds import (
    project_bounds, parse_bounds,
    compute_bounds_gradient_correction
)
from .line_search import backtracking_line_search
from .result import OptimizationResult


def bounded_bfgs(func, x0, jac=None, bounds=None, options=None):
    """
    BFGS with box constraints using projected gradient approach

    Parameters
    ----------
    func : callable
        Objective function f(x)
    x0 : ndarray
        Initial guess
    jac : callable, optional
        Gradient function
    bounds : sequence of tuples, optional
        Bounds for each variable as (lower, upper)
    options : dict, optional
        Optimization options

    Returns
    -------
    result : OptimizationResult
        Optimization result
    """
    if options is None:
        options = {}

    max_iter = options.get('max_iter', 100)
    verbose = options.get('verbose', 0)
    callback = options.get('callback', None)
    store_history = options.get('store_history', False)
    alpha_init = options.get('alpha_init', 1.0)

    # Initialize
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)

    # Parse and validate bounds
    if bounds is not None:
        bounds = parse_bounds(bounds, n)
        # Project initial point onto feasible region
        x = project_bounds(x, bounds)
    else:
        bounds = [(None, None)] * n

    # Initialize Hessian approximation
    B = np.eye(n)

    # Counters
    nfev = 0
    njev = 0

    # History
    history = {
        'x': [],
        'f': [],
        'grad_norm': [],
        'step_size': [],
        'active_bounds': []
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
        print(f"{'Iter':<6} {'f(x)':<14} {'||grad||':<12} {'alpha':<10} {'Active':<8}")
        print(f"{0:<6} {f:<14.6e} {np.linalg.norm(grad):<12.6e} {'---':<10} {0:<8}")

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

        # Correct gradient for active bounds
        grad_proj, active_set = compute_bounds_gradient_correction(x, grad, bounds)

        # Check convergence (using projected gradient)
        converged, conv_message = check_convergence(
            x, x_old, f, f_old, grad_proj, options
        )
        if converged:
            if verbose > 0:
                print(f"\n{conv_message}")
            return OptimizationResult(
                x=x, fun=f, grad=grad, success=True,
                message=conv_message, nit=iteration,
                nfev=nfev, njev=njev, nhev=0, history=history
            )

        # Compute search direction
        try:
            direction = -np.linalg.solve(B, grad_proj)
        except np.linalg.LinAlgError:
            direction = -grad_proj

        # Line search with projection
        def projected_func(alpha):
            x_new = project_bounds(x + alpha * direction, bounds)
            return func(x_new)

        # Simple backtracking for bounded case
        alpha = alpha_init
        f_new = projected_func(alpha)
        nfev += 1

        for _ in range(20):  # Max backtracking iterations
            if f_new < f + 1e-4 * alpha * np.dot(grad, direction):
                break
            alpha *= 0.5
            f_new = projected_func(alpha)
            nfev += 1

        # Update position (with projection)
        x_new = project_bounds(x + alpha * direction, bounds)
        f_new_actual = func(x_new)
        nfev += 1

        # Compute new gradient
        if jac is not None:
            grad_new = jac(x_new)
            njev += 1
        else:
            grad_new = numerical_gradient(func, x_new)
            nfev += 2 * n

        # BFGS update (only for free variables)
        s = x_new - x
        y = grad_new - grad

        ys = np.dot(y, s)
        if ys > 1e-10:
            Bs = B @ s
            sBs = np.dot(s, Bs)
            B = B + np.outer(y, y) / ys - np.outer(Bs, Bs) / sBs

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
            history['active_bounds'].append(len(active_set))

        # Callback
        if callback is not None:
            callback(x)

        # Verbose output
        if verbose > 0:
            grad_proj_new, active_set_new = compute_bounds_gradient_correction(
                x, grad, bounds
            )
            print(f"{iteration+1:<6} {f:<14.6e} {np.linalg.norm(grad_proj_new):<12.6e} "
                  f"{alpha:<10.4e} {len(active_set_new):<8}")

    # Max iterations reached
    message = f"Maximum iterations ({max_iter}) reached"
    if verbose > 0:
        print(f"\n{message}")

    return OptimizationResult(
        x=x, fun=f, grad=grad, success=False,
        message=message, nit=max_iter,
        nfev=nfev, njev=njev, nhev=0, history=history
    )
