"""
Newton Optimizer - A flexible Newton-method based optimization library

This library provides various Newton-method based optimization algorithms
for unconstrained and constrained optimization problems.
"""

from .core.optimizer import NewtonOptimizer, minimize
from .core.result import OptimizationResult

__version__ = '0.1.0'
__all__ = ['NewtonOptimizer', 'minimize', 'OptimizationResult']
