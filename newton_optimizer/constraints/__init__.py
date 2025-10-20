"""Constraint handling for optimization"""

from .bounds import project_bounds, check_bounds_feasibility
from .penalty import penalty_method

__all__ = [
    'project_bounds',
    'check_bounds_feasibility',
    'penalty_method',
]
