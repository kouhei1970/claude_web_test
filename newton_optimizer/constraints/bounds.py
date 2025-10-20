"""Box constraints (bounds) handling"""

import numpy as np


def project_bounds(x, bounds):
    """
    Project a point onto box constraints

    Parameters
    ----------
    x : ndarray
        Point to project
    bounds : sequence of tuples
        Bounds for each variable as (lower, upper).
        Use None for unbounded.

    Returns
    -------
    x_proj : ndarray
        Projected point satisfying bounds
    """
    x_proj = x.copy()

    for i, (lb, ub) in enumerate(bounds):
        if lb is not None:
            x_proj[i] = max(x_proj[i], lb)
        if ub is not None:
            x_proj[i] = min(x_proj[i], ub)

    return x_proj


def check_bounds_feasibility(x, bounds, tol=1e-10):
    """
    Check if a point satisfies box constraints

    Parameters
    ----------
    x : ndarray
        Point to check
    bounds : sequence of tuples
        Bounds for each variable
    tol : float, optional
        Tolerance for constraint violation

    Returns
    -------
    feasible : bool
        True if point satisfies bounds
    violation : float
        Maximum constraint violation
    """
    violation = 0.0

    for i, (lb, ub) in enumerate(bounds):
        if lb is not None:
            violation = max(violation, lb - x[i])
        if ub is not None:
            violation = max(violation, x[i] - ub)

    feasible = violation <= tol
    return feasible, max(0, violation)


def compute_bounds_gradient_correction(x, grad, bounds, tol=1e-10):
    """
    Compute gradient correction for active bound constraints

    When a variable is at its bound, zero out the gradient component
    if it points outside the feasible region.

    Parameters
    ----------
    x : ndarray
        Current point
    grad : ndarray
        Gradient at current point
    bounds : sequence of tuples
        Bounds for each variable
    tol : float, optional
        Tolerance for determining active constraints

    Returns
    -------
    grad_corrected : ndarray
        Corrected gradient
    active_set : list
        Indices of active constraints
    """
    grad_corrected = grad.copy()
    active_set = []

    for i, (lb, ub) in enumerate(bounds):
        # Lower bound active
        if lb is not None and abs(x[i] - lb) < tol:
            if grad[i] < 0:  # Gradient points outside feasible region
                grad_corrected[i] = 0
                active_set.append(('lower', i))

        # Upper bound active
        if ub is not None and abs(x[i] - ub) < tol:
            if grad[i] > 0:  # Gradient points outside feasible region
                grad_corrected[i] = 0
                active_set.append(('upper', i))

    return grad_corrected, active_set


def parse_bounds(bounds, n):
    """
    Parse and validate bounds specification

    Parameters
    ----------
    bounds : various formats
        - None: no bounds
        - sequence of (lower, upper) tuples
        - single (lower, upper) tuple applied to all variables
    n : int
        Number of variables

    Returns
    -------
    bounds_list : list of tuples
        Standardized bounds list
    """
    if bounds is None:
        return [(None, None)] * n

    # Check if single tuple for all variables
    if isinstance(bounds, tuple) and len(bounds) == 2:
        if not isinstance(bounds[0], (list, tuple)):
            # Single bound for all variables
            return [bounds] * n

    # List of bounds
    if len(bounds) != n:
        raise ValueError(f"Bounds length {len(bounds)} does not match number of variables {n}")

    return list(bounds)
