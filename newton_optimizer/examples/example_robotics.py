"""
Robotics and control application examples

This demonstrates how to use the Newton optimizer for common
robotics and control problems.
"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from newton_optimizer import minimize


def example1_simple_ik_2d():
    """
    Example 1: Simple 2D Inverse Kinematics

    A 2-link planar robot arm. Given target position (x_target, y_target),
    find joint angles (theta1, theta2).
    """
    print("=" * 70)
    print("Example 1: 2D Inverse Kinematics (2-link arm)")
    print("=" * 70)

    # Arm parameters
    L1 = 1.0  # Length of link 1
    L2 = 0.8  # Length of link 2

    # Target position
    x_target = 1.2
    y_target = 0.5

    print(f"Link lengths: L1={L1}, L2={L2}")
    print(f"Target position: ({x_target}, {y_target})")

    # Forward kinematics
    def forward_kinematics(theta):
        theta1, theta2 = theta
        x = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2)
        y = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2)
        return np.array([x, y])

    # Objective: minimize distance to target
    def objective(theta):
        pos = forward_kinematics(theta)
        error = pos - np.array([x_target, y_target])
        return np.sum(error**2)

    # Gradient (analytical)
    def gradient(theta):
        theta1, theta2 = theta
        pos = forward_kinematics(theta)
        error = pos - np.array([x_target, y_target])

        # Jacobian of forward kinematics
        J = np.array([
            [-L1*np.sin(theta1) - L2*np.sin(theta1+theta2), -L2*np.sin(theta1+theta2)],
            [ L1*np.cos(theta1) + L2*np.cos(theta1+theta2),  L2*np.cos(theta1+theta2)]
        ])

        # Gradient: 2 * J^T * error
        return 2 * J.T @ error

    # Solve IK
    result = minimize(
        objective,
        x0=[0.5, 0.5],  # Initial guess
        jac=gradient,
        method='bfgs',
        options={'verbose': 1, 'tol_grad': 1e-8}
    )

    theta_solution = result.x
    pos_achieved = forward_kinematics(theta_solution)

    print(f"\nSolution:")
    print(f"  Joint angles: theta1={np.rad2deg(theta_solution[0]):.2f}°, "
          f"theta2={np.rad2deg(theta_solution[1]):.2f}°")
    print(f"  Achieved position: ({pos_achieved[0]:.6f}, {pos_achieved[1]:.6f})")
    print(f"  Target position:   ({x_target}, {y_target})")
    print(f"  Error: {np.linalg.norm(pos_achieved - [x_target, y_target]):.6e}")
    print()


def example2_trajectory_optimization():
    """
    Example 2: Simple trajectory optimization

    Find a smooth trajectory that minimizes energy while reaching a target.
    """
    print("=" * 70)
    print("Example 2: Trajectory Optimization (minimum energy)")
    print("=" * 70)

    # Parameters
    n_points = 10  # Number of waypoints
    dt = 0.1      # Time step

    # Start and goal positions
    start = np.array([0.0, 0.0])
    goal = np.array([5.0, 3.0])

    print(f"Start: {start}, Goal: {goal}")
    print(f"Number of waypoints: {n_points}")

    # Decision variables: waypoints (excluding start and goal)
    # x = [x1, y1, x2, y2, ..., x_{n-2}, y_{n-2}]

    def objective(x):
        # Reshape to trajectory
        waypoints = x.reshape(-1, 2)
        trajectory = np.vstack([start, waypoints, goal])

        # Energy: sum of squared velocities
        velocities = np.diff(trajectory, axis=0) / dt
        energy = np.sum(velocities**2)

        # Smoothness: sum of squared accelerations
        accelerations = np.diff(velocities, axis=0) / dt
        smoothness = np.sum(accelerations**2)

        # Combined objective
        return energy + 0.1 * smoothness

    # Initial guess: linear interpolation
    x0 = np.zeros((n_points - 2, 2))
    for i in range(n_points - 2):
        alpha = (i + 1) / (n_points - 1)
        x0[i] = (1 - alpha) * start + alpha * goal

    result = minimize(
        objective,
        x0=x0.flatten(),
        method='lbfgs',
        options={'verbose': 1, 'max_iter': 100}
    )

    # Reconstruct trajectory
    waypoints_opt = result.x.reshape(-1, 2)
    trajectory_opt = np.vstack([start, waypoints_opt, goal])

    print(f"\nOptimized trajectory:")
    for i, point in enumerate(trajectory_opt):
        print(f"  Point {i}: ({point[0]:.3f}, {point[1]:.3f})")
    print(f"\nTotal energy: {result.fun:.6f}")
    print()


def example3_parameter_estimation():
    """
    Example 3: System identification / parameter estimation

    Estimate parameters of a dynamic system from measured data.
    """
    print("=" * 70)
    print("Example 3: Parameter Estimation (System Identification)")
    print("=" * 70)

    # True system: damped oscillator
    # m*x'' + c*x' + k*x = 0
    m_true = 1.0   # Mass
    c_true = 0.5   # Damping
    k_true = 4.0   # Stiffness

    print(f"True parameters: m={m_true}, c={c_true}, k={k_true}")

    # Generate synthetic measurement data
    dt = 0.01
    t = np.arange(0, 5, dt)
    n_samples = len(t)

    # Solve ODE to get "measured" data
    x = np.zeros(n_samples)
    v = np.zeros(n_samples)
    x[0] = 1.0  # Initial position
    v[0] = 0.0  # Initial velocity

    for i in range(1, n_samples):
        a = -(c_true/m_true)*v[i-1] - (k_true/m_true)*x[i-1]
        v[i] = v[i-1] + a*dt
        x[i] = x[i-1] + v[i]*dt

    # Add noise
    x_measured = x + np.random.randn(n_samples) * 0.01

    print(f"Generated {n_samples} measurement samples")

    # Estimate parameters
    def prediction_error(params):
        c_est, k_est = params
        m_est = 1.0  # Assume mass is known

        # Simulate with estimated parameters
        x_sim = np.zeros(n_samples)
        v_sim = np.zeros(n_samples)
        x_sim[0] = x_measured[0]
        v_sim[0] = 0.0

        for i in range(1, n_samples):
            a = -(c_est/m_est)*v_sim[i-1] - (k_est/m_est)*x_sim[i-1]
            v_sim[i] = v_sim[i-1] + a*dt
            x_sim[i] = x_sim[i-1] + v_sim[i]*dt

        # Mean squared error
        return np.mean((x_sim - x_measured)**2)

    # Estimate parameters
    result = minimize(
        prediction_error,
        x0=[0.3, 3.0],  # Initial guess
        method='bfgs',
        options={'verbose': 1, 'max_iter': 50}
    )

    c_est, k_est = result.x

    print(f"\nEstimated parameters:")
    print(f"  c = {c_est:.4f} (true: {c_true})")
    print(f"  k = {k_est:.4f} (true: {k_true})")
    print(f"  Error: c={abs(c_est-c_true):.4f}, k={abs(k_est-k_true):.4f}")
    print()


def example4_force_optimization():
    """
    Example 4: Contact force optimization

    Optimize contact forces for a robot grasping an object.
    """
    print("=" * 70)
    print("Example 4: Grasp Force Optimization")
    print("=" * 70)

    # Simple 2D grasp with 3 contact points
    # Contact points on a circular object
    n_contacts = 3
    radius = 0.1

    # Contact positions (equally spaced around circle)
    angles = np.linspace(0, 2*np.pi, n_contacts, endpoint=False)
    contact_positions = np.array([
        [radius * np.cos(a), radius * np.sin(a)] for a in angles
    ])

    # Contact normals (pointing inward)
    contact_normals = -contact_positions / np.linalg.norm(contact_positions, axis=1)[:, np.newaxis]

    # External wrench (force and torque) to resist
    external_force = np.array([0.0, -1.0])  # Downward force
    external_torque = 0.0

    print(f"Number of contacts: {n_contacts}")
    print(f"External force: {external_force}")

    def objective(forces):
        # forces = [f1, f2, f3] (magnitudes at each contact)

        # Total force balance
        total_force = np.sum([f * n for f, n in zip(forces, contact_normals)], axis=0)
        force_error = total_force - external_force

        # Total torque balance
        total_torque = np.sum([
            f * np.cross(pos, normal)
            for f, pos, normal in zip(forces, contact_positions, contact_normals)
        ])
        torque_error = total_torque - external_torque

        # Minimize force magnitudes while satisfying balance
        force_cost = np.sum(forces**2)

        # Penalty for constraint violation
        balance_penalty = 1000 * (np.sum(force_error**2) + torque_error**2)

        return force_cost + balance_penalty

    # Constraint: forces must be non-negative
    result = minimize(
        objective,
        x0=np.ones(n_contacts) * 0.5,
        method='bfgs',
        options={'verbose': 1}
    )

    forces_opt = result.x

    print(f"\nOptimal contact forces:")
    for i, f in enumerate(forces_opt):
        print(f"  Contact {i+1}: {f:.4f} N")

    # Verify balance
    total_force = np.sum([f * n for f, n in zip(forces_opt, contact_normals)], axis=0)
    print(f"\nForce balance check:")
    print(f"  Total force: {total_force}")
    print(f"  External force: {external_force}")
    print(f"  Error: {np.linalg.norm(total_force - external_force):.6e}")
    print()


if __name__ == '__main__':
    example1_simple_ik_2d()
    example2_trajectory_optimization()
    example3_parameter_estimation()
    example4_force_optimization()

    print("=" * 70)
    print("All robotics examples completed!")
    print("=" * 70)
