"""
Basic usage examples for Newton Optimizer
"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from newton_optimizer import NewtonOptimizer, minimize


def example1_simple_quadratic():
    """Example 1: Simple quadratic function"""
    print("=" * 70)
    print("Example 1: Minimizing a simple quadratic function")
    print("=" * 70)

    # Define objective function: f(x) = x^2 + y^2
    def func(x):
        return x[0]**2 + x[1]**2

    # Minimize using BFGS (default)
    result = minimize(func, x0=[5.0, 3.0], options={'verbose': 1})

    print(f"\nOptimal solution: x = {result.x}")
    print(f"Optimal value: f(x) = {result.fun:.6e}")
    print(f"Success: {result.success}")
    print()


def example2_rosenbrock():
    """Example 2: Rosenbrock function (classic test problem)"""
    print("=" * 70)
    print("Example 2: Rosenbrock function")
    print("  f(x,y) = (1-x)^2 + 100*(y-x^2)^2")
    print("  Minimum at (1, 1)")
    print("=" * 70)

    def rosenbrock(x):
        return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2

    # Try different methods
    methods = ['newton', 'bfgs', 'lbfgs']

    for method in methods:
        print(f"\nUsing {method.upper()} method:")
        print("-" * 50)

        optimizer = NewtonOptimizer(method=method)
        result = optimizer.minimize(
            rosenbrock,
            x0=[0.0, 0.0],
            options={'verbose': 1, 'max_iter': 100}
        )

        print(f"Solution: {result.x}")
        print(f"Function value: {result.fun:.6e}")
        print(f"Iterations: {result.nit}")


def example3_with_gradient():
    """Example 3: Providing analytical gradient"""
    print("\n" + "=" * 70)
    print("Example 3: Optimization with analytical gradient")
    print("=" * 70)

    def func(x):
        return x[0]**2 + 2*x[1]**2 + x[0]*x[1]

    def grad(x):
        return np.array([2*x[0] + x[1], 4*x[1] + x[0]])

    print("Without gradient (numerical differentiation):")
    result1 = minimize(func, x0=[5.0, 5.0], options={'verbose': 0})
    print(f"  Solution: {result1.x}, Function evals: {result1.nfev}")

    print("\nWith analytical gradient:")
    result2 = minimize(func, x0=[5.0, 5.0], jac=grad, options={'verbose': 0})
    print(f"  Solution: {result2.x}, Function evals: {result2.nfev}")
    print(f"\n  Analytical gradient reduced function evaluations!")
    print()


def example4_with_hessian():
    """Example 4: Newton method with analytical Hessian"""
    print("=" * 70)
    print("Example 4: Newton method with analytical Hessian")
    print("=" * 70)

    def func(x):
        return x[0]**2 + x[1]**2 + 0.5*x[0]*x[1]

    def grad(x):
        return np.array([2*x[0] + 0.5*x[1], 2*x[1] + 0.5*x[0]])

    def hess(x):
        return np.array([[2, 0.5], [0.5, 2]])

    result = minimize(
        func, x0=[10.0, 10.0],
        method='newton',
        jac=grad,
        hess=hess,
        options={'verbose': 1, 'max_iter': 20}
    )

    print(f"\nSolution: {result.x}")
    print(f"Function value: {result.fun:.6e}")
    print(f"Iterations: {result.nit} (very fast with exact Hessian!)")
    print()


def example5_multidimensional():
    """Example 5: Higher-dimensional problem"""
    print("=" * 70)
    print("Example 5: 10-dimensional sphere function")
    print("  f(x) = sum(x_i^2)")
    print("=" * 70)

    n = 10

    def sphere(x):
        return np.sum(x**2)

    x0 = np.random.randn(n) * 5  # Random starting point

    result = minimize(
        sphere, x0=x0,
        method='lbfgs',  # L-BFGS is good for higher dimensions
        options={'verbose': 1, 'max_iter': 50}
    )

    print(f"\nStarting point norm: {np.linalg.norm(x0):.6f}")
    print(f"Final point norm: {np.linalg.norm(result.x):.6e}")
    print(f"Function value: {result.fun:.6e}")
    print()


def example6_callback():
    """Example 6: Using callback for custom monitoring"""
    print("=" * 70)
    print("Example 6: Custom callback for monitoring")
    print("=" * 70)

    def func(x):
        return (x[0] - 3)**2 + (x[1] + 2)**2

    # Custom callback to track progress
    iterations = []

    def my_callback(x):
        iterations.append(x.copy())
        if len(iterations) % 5 == 0:
            print(f"  Iteration {len(iterations)}: x = [{x[0]:.4f}, {x[1]:.4f}]")

    result = minimize(
        func, x0=[0.0, 0.0],
        options={'callback': my_callback, 'verbose': 0}
    )

    print(f"\nTotal iterations: {len(iterations)}")
    print(f"Final solution: {result.x}")
    print(f"Expected solution: [3, -2]")
    print()


if __name__ == '__main__':
    example1_simple_quadratic()
    example2_rosenbrock()
    example3_with_gradient()
    example4_with_hessian()
    example5_multidimensional()
    example6_callback()

    print("=" * 70)
    print("All examples completed!")
    print("=" * 70)
