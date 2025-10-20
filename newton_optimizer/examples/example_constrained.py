"""
Constrained optimization examples (Phase 2)

Demonstrates box constraints, equality constraints, and inequality constraints.
"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from newton_optimizer import minimize


def example1_box_constraints():
    """
    Example 1: Optimization with box constraints

    Find the minimum of f(x,y) = (x-3)^2 + (y-3)^2
    subject to 0 <= x, y <= 2
    """
    print("=" * 70)
    print("Example 1: Box Constraints")
    print("  Minimize f(x,y) = (x-3)^2 + (y-3)^2")
    print("  Subject to: 0 <= x, y <= 2")
    print("=" * 70)

    def func(x):
        return (x[0] - 3)**2 + (x[1] - 3)**2

    # Unconstrained minimum would be at (3, 3)
    # But we constrain to [0, 2] x [0, 2]
    bounds = [(0, 2), (0, 2)]

    result = minimize(
        func,
        x0=[0.5, 0.5],
        bounds=bounds,
        method='bfgs',
        options={'verbose': 1}
    )

    print(f"\nOptimal solution: {result.x}")
    print(f"Optimal value: {result.fun:.6f}")
    print(f"Unconstrained optimum would be at: [3, 3]")
    print(f"Constrained optimum is at: {result.x}")
    print()


def example2_resource_allocation():
    """
    Example 2: Resource allocation problem

    Maximize utility U(x,y) = x^0.5 + y^0.5
    subject to: x + 2*y <= 10 (budget constraint)
                x, y >= 0
    """
    print("=" * 70)
    print("Example 2: Resource Allocation")
    print("  Maximize U(x,y) = sqrt(x) + sqrt(y)")
    print("  Subject to: x + 2*y <= 10  (budget)")
    print("              x, y >= 0")
    print("=" * 70)

    # Minimize negative utility to maximize
    def func(x):
        return -(np.sqrt(x[0]) + np.sqrt(x[1]))

    def grad(x):
        return np.array([
            -0.5 / np.sqrt(x[0] + 1e-10),
            -0.5 / np.sqrt(x[1] + 1e-10)
        ])

    # Budget constraint: x + 2*y <= 10  =>  10 - x - 2*y >= 0
    def budget_constraint(x):
        return 10 - x[0] - 2*x[1]

    bounds = [(0, None), (0, None)]  # x, y >= 0
    constraints = {'type': 'ineq', 'fun': budget_constraint}

    result = minimize(
        func,
        x0=[1.0, 1.0],
        jac=grad,
        bounds=bounds,
        constraints=constraints,
        method='bfgs',
        options={'verbose': 1, 'max_iter': 100}
    )

    print(f"\nOptimal allocation:")
    print(f"  x = {result.x[0]:.4f}")
    print(f"  y = {result.x[1]:.4f}")
    print(f"Maximum utility: {-result.fun:.4f}")
    print(f"Budget used: {result.x[0] + 2*result.x[1]:.4f} / 10")
    print()


def example3_constrained_rosenbrock():
    """
    Example 3: Constrained Rosenbrock problem

    Minimize Rosenbrock function subject to circular constraint
    """
    print("=" * 70)
    print("Example 3: Constrained Rosenbrock Function")
    print("  Minimize f(x,y) = (1-x)^2 + 100*(y-x^2)^2")
    print("  Subject to: (x-0.5)^2 + (y-0.5)^2 <= 0.5^2  (inside circle)")
    print("=" * 70)

    def rosenbrock(x):
        return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2

    def grad_rosenbrock(x):
        dfdx0 = -2*(1 - x[0]) - 400*x[0]*(x[1] - x[0]**2)
        dfdx1 = 200*(x[1] - x[0]**2)
        return np.array([dfdx0, dfdx1])

    # Circle constraint: (x-0.5)^2 + (y-0.5)^2 <= 0.25
    # Rewrite as: 0.25 - (x-0.5)^2 - (y-0.5)^2 >= 0
    def circle_constraint(x):
        return 0.25 - (x[0] - 0.5)**2 - (x[1] - 0.5)**2

    constraints = {'type': 'ineq', 'fun': circle_constraint}

    result = minimize(
        rosenbrock,
        x0=[0.5, 0.5],
        jac=grad_rosenbrock,
        constraints=constraints,
        method='bfgs',
        options={'verbose': 1, 'max_iter': 100}
    )

    print(f"\nOptimal solution: {result.x}")
    print(f"Optimal value: {result.fun:.6e}")
    print(f"Unconstrained optimum is at: [1, 1]")
    print(f"Constraint value: {circle_constraint(result.x):.6f} (should be >= 0)")
    print()


def example4_portfolio_optimization():
    """
    Example 4: Portfolio optimization

    Minimize risk (variance) subject to target return
    """
    print("=" * 70)
    print("Example 4: Portfolio Optimization")
    print("  Minimize portfolio risk")
    print("  Subject to: target return >= 5%")
    print("              sum of weights = 1")
    print("              weights >= 0")
    print("=" * 70)

    # Three assets with expected returns and covariance
    expected_returns = np.array([0.03, 0.06, 0.09])  # 3%, 6%, 9%

    # Covariance matrix (simplified)
    cov_matrix = np.array([
        [0.001, 0.0005, 0.0002],
        [0.0005, 0.004, 0.001],
        [0.0002, 0.001, 0.009]
    ])

    target_return = 0.05  # 5% target return

    # Portfolio variance: w^T * Sigma * w
    def portfolio_variance(w):
        return w @ cov_matrix @ w

    # Expected return: w^T * r
    def portfolio_return(w):
        return w @ expected_returns

    # Constraints
    # 1. Sum of weights = 1
    def sum_constraint(w):
        return np.sum(w) - 1

    # 2. Target return >= 5%
    def return_constraint(w):
        return portfolio_return(w) - target_return

    bounds = [(0, 1)] * 3  # Each weight between 0 and 1

    constraints = [
        {'type': 'eq', 'fun': sum_constraint},
        {'type': 'ineq', 'fun': return_constraint}
    ]

    result = minimize(
        portfolio_variance,
        x0=[0.33, 0.33, 0.34],
        bounds=bounds,
        constraints=constraints,
        method='bfgs',
        options={'verbose': 1, 'max_iter': 100}
    )

    weights = result.x
    print(f"\nOptimal portfolio weights:")
    for i, w in enumerate(weights):
        print(f"  Asset {i+1}: {w*100:.2f}%  (expected return: {expected_returns[i]*100:.1f}%)")

    print(f"\nPortfolio expected return: {portfolio_return(weights)*100:.2f}%")
    print(f"Portfolio variance: {result.fun:.6f}")
    print(f"Portfolio std deviation: {np.sqrt(result.fun)*100:.2f}%")
    print()


def example5_robot_workspace():
    """
    Example 5: Robot end-effector positioning with workspace constraints

    Position robot end-effector subject to workspace limits
    """
    print("=" * 70)
    print("Example 5: Robot Workspace Constraints")
    print("  Find joint angles to reach target position")
    print("  Subject to: joint angle limits")
    print("=" * 70)

    # 2-link planar robot
    L1, L2 = 1.0, 0.8
    target = np.array([1.0, 0.7])

    def forward_kinematics(theta):
        x = L1 * np.cos(theta[0]) + L2 * np.cos(theta[0] + theta[1])
        y = L1 * np.sin(theta[0]) + L2 * np.sin(theta[1] + theta[1])
        return np.array([x, y])

    def objective(theta):
        pos = forward_kinematics(theta)
        return np.sum((pos - target)**2)

    # Joint limits: -pi/2 to pi/2 for both joints
    bounds = [(-np.pi/2, np.pi/2), (-np.pi/2, np.pi/2)]

    result = minimize(
        objective,
        x0=[0.3, 0.3],
        bounds=bounds,
        method='bfgs',
        options={'verbose': 1}
    )

    theta_solution = result.x
    pos_achieved = forward_kinematics(theta_solution)

    print(f"\nJoint angles:")
    print(f"  theta1: {np.rad2deg(theta_solution[0]):.2f}°")
    print(f"  theta2: {np.rad2deg(theta_solution[1]):.2f}°")
    print(f"\nAchieved position: ({pos_achieved[0]:.4f}, {pos_achieved[1]:.4f})")
    print(f"Target position:   ({target[0]}, {target[1]})")
    print(f"Error: {np.linalg.norm(pos_achieved - target):.6e}")
    print()


if __name__ == '__main__':
    example1_box_constraints()
    example2_resource_allocation()
    example3_constrained_rosenbrock()
    example4_portfolio_optimization()
    example5_robot_workspace()

    print("=" * 70)
    print("All constrained optimization examples completed!")
    print("=" * 70)
