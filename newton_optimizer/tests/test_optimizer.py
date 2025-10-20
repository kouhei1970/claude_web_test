"""Test cases for optimization algorithms"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from newton_optimizer import NewtonOptimizer, minimize


def test_quadratic_newton():
    """Test Newton method on simple quadratic function"""
    print("Testing Newton method on quadratic function...")

    def func(x):
        return x[0]**2 + x[1]**2

    def grad(x):
        return np.array([2*x[0], 2*x[1]])

    def hess(x):
        return np.array([[2, 0], [0, 2]])

    optimizer = NewtonOptimizer(method='newton')
    result = optimizer.minimize(
        func, x0=[5.0, 5.0], jac=grad, hess=hess,
        options={'verbose': 1, 'max_iter': 20}
    )

    print(result)
    assert result.success, "Optimization should converge"
    assert np.allclose(result.x, [0, 0], atol=1e-5), f"Expected [0, 0], got {result.x}"
    print("✓ Newton method test passed\n")


def test_rosenbrock_bfgs():
    """Test BFGS on Rosenbrock function"""
    print("Testing BFGS on Rosenbrock function...")

    def rosenbrock(x):
        return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2

    def grad_rosenbrock(x):
        dfdx0 = -2*(1 - x[0]) - 400*x[0]*(x[1] - x[0]**2)
        dfdx1 = 200*(x[1] - x[0]**2)
        return np.array([dfdx0, dfdx1])

    result = minimize(
        rosenbrock, x0=[0.0, 0.0], method='bfgs',
        jac=grad_rosenbrock,
        options={'verbose': 1, 'max_iter': 100}
    )

    print(result)
    assert result.success, "Optimization should converge"
    assert np.allclose(result.x, [1, 1], atol=1e-3), f"Expected [1, 1], got {result.x}"
    print("✓ BFGS test passed\n")


def test_rosenbrock_lbfgs():
    """Test L-BFGS on Rosenbrock function"""
    print("Testing L-BFGS on Rosenbrock function...")

    def rosenbrock(x):
        return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2

    optimizer = NewtonOptimizer(method='lbfgs')
    result = optimizer.minimize(
        rosenbrock, x0=[0.0, 0.0],
        options={'verbose': 1, 'max_iter': 100, 'm': 5}
    )

    print(result)
    assert result.success, "Optimization should converge"
    assert np.allclose(result.x, [1, 1], atol=1e-3), f"Expected [1, 1], got {result.x}"
    print("✓ L-BFGS test passed\n")


def test_sphere_function():
    """Test on n-dimensional sphere function"""
    print("Testing on 5D sphere function...")

    n = 5

    def sphere(x):
        return np.sum(x**2)

    result = minimize(
        sphere, x0=np.ones(n) * 3.0, method='bfgs',
        options={'verbose': 1, 'tol_grad': 1e-6}
    )

    print(result)
    assert result.success, "Optimization should converge"
    assert np.allclose(result.x, np.zeros(n), atol=1e-4), \
        f"Expected zeros, got {result.x}"
    print("✓ Sphere function test passed\n")


def test_numerical_derivatives():
    """Test numerical gradient and Hessian computation"""
    print("Testing numerical derivatives...")

    from newton_optimizer.utils.derivatives import numerical_gradient, numerical_hessian

    def func(x):
        return x[0]**2 + 2*x[1]**2 + x[0]*x[1]

    def grad_exact(x):
        return np.array([2*x[0] + x[1], 4*x[1] + x[0]])

    def hess_exact(x):
        return np.array([[2, 1], [1, 4]])

    x_test = np.array([1.0, 2.0])

    grad_num = numerical_gradient(func, x_test)
    grad_exact_val = grad_exact(x_test)

    print(f"Numerical gradient: {grad_num}")
    print(f"Exact gradient:     {grad_exact_val}")
    assert np.allclose(grad_num, grad_exact_val, atol=1e-5), \
        "Numerical gradient should match exact gradient"

    hess_num = numerical_hessian(func, x_test)
    hess_exact_val = hess_exact(x_test)

    print(f"Numerical Hessian:\n{hess_num}")
    print(f"Exact Hessian:\n{hess_exact_val}")
    assert np.allclose(hess_num, hess_exact_val, atol=1e-4), \
        "Numerical Hessian should match exact Hessian"

    print("✓ Numerical derivatives test passed\n")


def test_callback_and_history():
    """Test callback function and history storage"""
    print("Testing callback and history...")

    def func(x):
        return x[0]**2 + x[1]**2

    iterations = []

    def callback(x):
        iterations.append(x.copy())

    result = minimize(
        func, x0=[5.0, 3.0], method='bfgs',
        options={'callback': callback, 'store_history': True, 'verbose': 0}
    )

    print(f"Number of iterations: {len(iterations)}")
    print(f"History keys: {result.history.keys()}")
    print(f"History length: {len(result.history['f'])}")

    assert len(iterations) > 0, "Callback should be called"
    assert len(result.history['f']) > 0, "History should be stored"
    print("✓ Callback and history test passed\n")


if __name__ == '__main__':
    print("=" * 70)
    print("Running Newton Optimizer Tests")
    print("=" * 70 + "\n")

    try:
        test_numerical_derivatives()
        test_quadratic_newton()
        test_rosenbrock_bfgs()
        test_rosenbrock_lbfgs()
        test_sphere_function()
        test_callback_and_history()

        print("=" * 70)
        print("All tests passed! ✓")
        print("=" * 70)

    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
