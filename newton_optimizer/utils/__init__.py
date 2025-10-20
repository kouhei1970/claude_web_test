"""Utility functions for optimization"""

from .derivatives import numerical_gradient, numerical_hessian
from .convergence import check_convergence
from .regularization import regularize_hessian

__all__ = [
    'numerical_gradient',
    'numerical_hessian',
    'check_convergence',
    'regularize_hessian'
]
