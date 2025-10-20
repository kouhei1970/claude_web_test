"""Main optimizer interface"""

import numpy as np
from .newton import newton_method
from .bfgs import bfgs_method, lbfgs_method
from .result import OptimizationResult


class NewtonOptimizer:
    """
    Main interface for Newton-based optimization methods

    This class provides a unified interface for various Newton-based
    optimization algorithms including standard Newton, BFGS, and L-BFGS.

    Examples
    --------
    >>> optimizer = NewtonOptimizer(method='bfgs')
    >>> result = optimizer.minimize(func, x0=[0, 0])
    >>> print(result.x)
    """

    METHODS = {
        'newton': newton_method,
        'bfgs': bfgs_method,
        'lbfgs': lbfgs_method,
        'l-bfgs': lbfgs_method,
    }

    def __init__(self, method='bfgs'):
        """
        Initialize optimizer

        Parameters
        ----------
        method : str, optional
            Optimization method to use (default: 'bfgs')
            Options: 'newton', 'bfgs', 'lbfgs'
        """
        method_lower = method.lower()
        if method_lower not in self.METHODS:
            raise ValueError(
                f"Unknown method '{method}'. "
                f"Available methods: {list(self.METHODS.keys())}"
            )
        self.method = method_lower

    def minimize(self, fun, x0, jac=None, hess=None, bounds=None,
                constraints=None, options=None):
        """
        Minimize objective function

        Parameters
        ----------
        fun : callable
            Objective function f(x) to minimize
        x0 : array_like
            Initial guess
        jac : callable, optional
            Gradient function. If None, numerical gradient is computed.
        hess : callable, optional
            Hessian function. Only used for 'newton' method.
            If None, numerical Hessian is computed.
        bounds : sequence of tuples, optional
            Bounds for variables (not yet implemented)
        constraints : dict or list of dicts, optional
            Constraints (not yet implemented)
        options : dict, optional
            Solver options:
            - max_iter : int
              Maximum number of iterations (default: 100)
            - tol_grad : float
              Gradient tolerance (default: 1e-6)
            - tol_step : float
              Step size tolerance (default: 1e-8)
            - tol_func : float
              Function value tolerance (default: 1e-10)
            - verbose : int
              Verbosity level 0, 1, 2 (default: 0)
            - callback : callable
              Called as callback(x) after each iteration
            - store_history : bool
              Store optimization history (default: False)

            Method-specific options:
            - For 'newton':
              - line_search : bool (default: True)
              - alpha_init : float (default: 1.0)
              - regularization : float (default: 1e-8)
            - For 'bfgs':
              - line_search : str (default: 'wolfe')
                Options: 'wolfe', 'backtracking'
            - For 'lbfgs':
              - m : int (default: 10)
                Number of vector pairs to store

        Returns
        -------
        result : OptimizationResult
            Optimization result object with attributes:
            - x : Optimal solution
            - fun : Objective function value at solution
            - grad : Gradient at solution
            - success : Whether optimization succeeded
            - message : Termination message
            - nit : Number of iterations
            - nfev : Number of function evaluations
            - njev : Number of gradient evaluations
            - nhev : Number of Hessian evaluations
        """
        # Validate inputs
        x0 = np.asarray(x0, dtype=float)

        if options is None:
            options = {}

        # Check for unsupported features
        if bounds is not None:
            raise NotImplementedError("Bounds constraints not yet implemented")

        if constraints is not None:
            raise NotImplementedError("General constraints not yet implemented")

        # Select and run method
        method_func = self.METHODS[self.method]

        if self.method == 'newton':
            result = method_func(fun, x0, jac=jac, hess=hess, options=options)
        else:
            # BFGS and L-BFGS don't use Hessian
            result = method_func(fun, x0, jac=jac, options=options)

        return result

    def __repr__(self):
        return f"NewtonOptimizer(method='{self.method}')"


def minimize(fun, x0, method='bfgs', jac=None, hess=None, bounds=None,
            constraints=None, options=None):
    """
    Convenience function for minimization (scipy-like interface)

    Parameters
    ----------
    fun : callable
        Objective function f(x) to minimize
    x0 : array_like
        Initial guess
    method : str, optional
        Optimization method (default: 'bfgs')
    jac : callable, optional
        Gradient function
    hess : callable, optional
        Hessian function
    bounds : sequence of tuples, optional
        Variable bounds
    constraints : dict or list of dicts, optional
        Constraints
    options : dict, optional
        Solver options

    Returns
    -------
    result : OptimizationResult
        Optimization result

    Examples
    --------
    >>> def rosenbrock(x):
    ...     return (1-x[0])**2 + 100*(x[1]-x[0]**2)**2
    >>> result = minimize(rosenbrock, [0, 0])
    >>> print(result.x)
    """
    optimizer = NewtonOptimizer(method=method)
    return optimizer.minimize(
        fun, x0, jac=jac, hess=hess,
        bounds=bounds, constraints=constraints,
        options=options
    )
