"""Test cases for constrained optimization (Phase 2)"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from newton_optimizer import minimize


def test_box_constraints():
    """Test optimization with box constraints"""
    print("Testing box constraints...")

    # Minimize x^2 + y^2 subject to -0.5 <= x, y <= 0.5
    def func(x):
        return x[0]**2 + x[1]**2

    bounds = [(-0.5, 0.5), (-0.5, 0.5)]

    result = minimize(
        func, x0=[2.0, 2.0],
        bounds=bounds,
        method='bfgs',
        options={'verbose': 1, 'max_iter': 50}
    )

    print(result)

    # Check that solution respects bounds
    assert -0.5 <= result.x[0] <= 0.5, f"x[0] = {result.x[0]} violates bounds"
    assert -0.5 <= result.x[1] <= 0.5, f"x[1] = {result.x[1]} violates bounds"

    # Minimum should be at origin (0, 0), but constrained to bounds
    # Since we start outside, we expect to hit the bounds
    print(f"Solution: {result.x}")
    print("✓ Box constraints test passed\n")


def test_equality_constraint():
    """Test optimization with equality constraint"""
    print("Testing equality constraint...")

    # Minimize (x-1)^2 + (y-2)^2 subject to x + y = 1
    def func(x):
        return (x[0] - 1)**2 + (x[1] - 2)**2

    def constraint_eq(x):
        return x[0] + x[1] - 1  # x + y - 1 = 0

    constraints = {'type': 'eq', 'fun': constraint_eq}

    result = minimize(
        func, x0=[0.0, 0.0],
        constraints=constraints,
        method='bfgs',
        options={'verbose': 1, 'max_iter': 100, 'tol_constraint': 1e-5}
    )

    print(result)

    # Check constraint satisfaction
    constraint_violation = abs(constraint_eq(result.x))
    print(f"Constraint violation: {constraint_violation:.6e}")
    assert constraint_violation < 1e-4, f"Constraint violated: {constraint_violation}"

    # Analytical solution: minimize (x-1)^2 + (y-2)^2 s.t. x+y=1
    # Using Lagrange multipliers: x = 0, y = 1
    print(f"Solution: {result.x}")
    print(f"Expected approximately: [0, 1]")
    print("✓ Equality constraint test passed\n")


def test_inequality_constraint():
    """Test optimization with inequality constraint"""
    print("Testing inequality constraint...")

    # Minimize x^2 + y^2 subject to x + y >= 1
    def func(x):
        return x[0]**2 + x[1]**2

    def constraint_ineq(x):
        return x[0] + x[1] - 1  # x + y - 1 >= 0

    constraints = {'type': 'ineq', 'fun': constraint_ineq}

    result = minimize(
        func, x0=[0.0, 0.0],
        constraints=constraints,
        method='bfgs',
        options={'verbose': 1, 'max_iter': 100, 'tol_constraint': 1e-5}
    )

    print(result)

    # Check constraint satisfaction
    constraint_value = constraint_ineq(result.x)
    print(f"Constraint value (should be >= 0): {constraint_value:.6e}")
    assert constraint_value >= -1e-4, f"Inequality constraint violated: {constraint_value}"

    # Analytical solution: minimize x^2 + y^2 s.t. x+y >= 1
    # Minimum is at x = y = 0.5 (on the constraint boundary)
    print(f"Solution: {result.x}")
    print(f"Expected approximately: [0.5, 0.5]")
    print("✓ Inequality constraint test passed\n")


def test_bounds_and_constraints():
    """Test optimization with both bounds and constraints"""
    print("Testing bounds and constraints together...")

    # Minimize (x-2)^2 + (y-2)^2
    # subject to: x + y >= 1.5 and 0 <= x, y <= 2
    def func(x):
        return (x[0] - 2)**2 + (x[1] - 2)**2

    def constraint_ineq(x):
        return x[0] + x[1] - 1.5

    bounds = [(0, 2), (0, 2)]
    constraints = {'type': 'ineq', 'fun': constraint_ineq}

    result = minimize(
        func, x0=[0.5, 0.5],
        bounds=bounds,
        constraints=constraints,
        method='bfgs',
        options={'verbose': 1, 'max_iter': 100}
    )

    print(result)

    # Check bounds
    assert 0 <= result.x[0] <= 2, f"x[0] violates bounds"
    assert 0 <= result.x[1] <= 2, f"x[1] violates bounds"

    # Check inequality
    assert constraint_ineq(result.x) >= -1e-4, "Inequality violated"

    print(f"Solution: {result.x}")
    print("✓ Bounds and constraints test passed\n")


def test_circle_constraint():
    """Test optimization on a circle"""
    print("Testing circle constraint...")

    # Maximize x + y subject to x^2 + y^2 = 1
    def func(x):
        return -(x[0] + x[1])  # Minimize negative to maximize

    def circle_constraint(x):
        return x[0]**2 + x[1]**2 - 1  # x^2 + y^2 - 1 = 0

    constraints = {'type': 'eq', 'fun': circle_constraint}

    result = minimize(
        func, x0=[0.5, 0.5],
        constraints=constraints,
        method='bfgs',
        options={'verbose': 1, 'max_iter': 100}
    )

    print(result)

    # Check constraint
    constraint_viol = abs(circle_constraint(result.x))
    print(f"Circle constraint violation: {constraint_viol:.6e}")
    assert constraint_viol < 1e-3, f"Circle constraint violated"

    # Analytical solution: maximum at x = y = 1/sqrt(2)
    expected = 1.0 / np.sqrt(2)
    print(f"Solution: {result.x}")
    print(f"Expected approximately: [{expected:.4f}, {expected:.4f}]")
    print("✓ Circle constraint test passed\n")


if __name__ == '__main__':
    print("=" * 70)
    print("Running Phase 2 Constraint Tests")
    print("=" * 70 + "\n")

    try:
        test_box_constraints()
        test_equality_constraint()
        test_inequality_constraint()
        test_bounds_and_constraints()
        test_circle_constraint()

        print("=" * 70)
        print("All Phase 2 constraint tests passed! ✓")
        print("=" * 70)

    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
