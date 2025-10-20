"""Optimization result class"""

import numpy as np


class OptimizationResult:
    """
    Represents the result of an optimization

    Attributes
    ----------
    x : ndarray
        Optimal solution
    fun : float
        Objective function value at optimal solution
    grad : ndarray
        Gradient at optimal solution
    success : bool
        Whether optimization converged successfully
    message : str
        Message describing the termination reason
    nit : int
        Number of iterations performed
    nfev : int
        Number of function evaluations
    njev : int
        Number of Jacobian/gradient evaluations
    nhev : int
        Number of Hessian evaluations
    history : dict, optional
        Optimization history (if enabled)
    warm_start_info : dict, optional
        Information for warm starting future optimizations
    """

    def __init__(self, x, fun, grad=None, success=False, message="",
                 nit=0, nfev=0, njev=0, nhev=0, history=None, warm_start_info=None):
        """
        Initialize optimization result

        Parameters
        ----------
        x : ndarray
            Optimal solution
        fun : float
            Objective function value
        grad : ndarray, optional
            Gradient at solution
        success : bool
            Convergence flag
        message : str
            Termination message
        nit : int
            Number of iterations
        nfev : int
            Number of function evaluations
        njev : int
            Number of gradient evaluations
        nhev : int
            Number of Hessian evaluations
        history : dict, optional
            Optimization history
        warm_start_info : dict, optional
            Warm start information for next optimization
        """
        self.x = np.asarray(x)
        self.fun = fun
        self.grad = np.asarray(grad) if grad is not None else None
        self.success = success
        self.message = message
        self.nit = nit
        self.nfev = nfev
        self.njev = njev
        self.nhev = nhev
        self.history = history if history is not None else {}
        self.warm_start_info = warm_start_info if warm_start_info is not None else {}

    def __repr__(self):
        """String representation of result"""
        lines = [
            "OptimizationResult:",
            f"  success: {self.success}",
            f"  message: {self.message}",
            f"  fun: {self.fun:.6e}",
            f"  nit: {self.nit}",
            f"  nfev: {self.nfev}",
            f"  njev: {self.njev}",
            f"  nhev: {self.nhev}",
        ]

        if self.grad is not None:
            grad_norm = np.linalg.norm(self.grad)
            lines.append(f"  ||grad||: {grad_norm:.6e}")

        return "\n".join(lines)

    def __str__(self):
        """User-friendly string representation"""
        return self.__repr__()
