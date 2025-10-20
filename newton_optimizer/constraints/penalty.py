"""Penalty method for constrained optimization"""

import numpy as np


def penalty_method(func, x0, jac=None, constraints=None, bounds=None,
                  penalty_param=1.0, penalty_increase=10.0,
                  max_outer=10, options=None):
    """
    Penalty method for constrained optimization

    Solves constrained optimization by adding penalty terms:
    min f(x) + mu * sum(c_i(x)^2)  (equality constraints)
                + mu * sum(max(0, g_i(x))^2)  (inequality constraints)

    where mu is progressively increased until constraints are satisfied.

    Parameters
    ----------
    func : callable
        Objective function f(x)
    x0 : ndarray
        Initial guess
    jac : callable, optional
        Gradient of objective function
    constraints : list of dicts, optional
        Constraint specifications:
        - {'type': 'eq', 'fun': callable}  for equality h(x) = 0
        - {'type': 'ineq', 'fun': callable}  for inequality g(x) >= 0
        - {'type': 'ineq', 'fun': callable, 'jac': callable}  with Jacobian
    bounds : sequence of tuples, optional
        Box constraints (handled separately)
    penalty_param : float, optional
        Initial penalty parameter (default: 1.0)
    penalty_increase : float, optional
        Factor to increase penalty (default: 10.0)
    max_outer : int, optional
        Maximum outer iterations (default: 10)
    options : dict, optional
        Options for inner optimization

    Returns
    -------
    result : OptimizationResult
        Optimization result
    """
    if options is None:
        options = {}

    if constraints is None:
        # No constraints, just solve directly
        from ..core.bfgs import bfgs_method
        from ..core.bounded_bfgs import bounded_bfgs
        if bounds is not None:
            return bounded_bfgs(func, x0, jac=jac, bounds=bounds, options=options)
        else:
            return bfgs_method(func, x0, jac=jac, options=options)

    # Parse constraints
    eq_constraints = []
    ineq_constraints = []

    if isinstance(constraints, dict):
        constraints = [constraints]

    for con in constraints:
        if con['type'] == 'eq':
            eq_constraints.append(con)
        elif con['type'] == 'ineq':
            ineq_constraints.append(con)
        else:
            raise ValueError(f"Unknown constraint type: {con['type']}")

    x = np.asarray(x0, dtype=float).copy()
    mu = penalty_param

    verbose = options.get('verbose', 0)

    if verbose > 0:
        print("\n" + "="*70)
        print("Penalty Method for Constrained Optimization")
        print("="*70)

    for outer_iter in range(max_outer):
        if verbose > 0:
            print(f"\nOuter iteration {outer_iter + 1}, penalty parameter mu = {mu:.2e}")

        # Define penalized objective function
        def penalized_func(x_val):
            f_val = func(x_val)

            # Add equality constraint penalties
            for con in eq_constraints:
                h_val = con['fun'](x_val)
                if np.isscalar(h_val):
                    f_val += mu * h_val**2
                else:
                    f_val += mu * np.sum(h_val**2)

            # Add inequality constraint penalties
            for con in ineq_constraints:
                g_val = con['fun'](x_val)
                if np.isscalar(g_val):
                    f_val += mu * max(0, -g_val)**2
                else:
                    f_val += mu * np.sum(np.maximum(0, -g_val)**2)

            return f_val

        # Define penalized gradient (if original gradient provided)
        penalized_jac = None
        if jac is not None:
            def penalized_jac(x_val):
                grad_val = jac(x_val)

                # Add equality constraint gradient contributions
                for con in eq_constraints:
                    h_val = con['fun'](x_val)
                    if 'jac' in con:
                        dh = con['jac'](x_val)
                    else:
                        # Numerical gradient of constraint
                        from ..utils.derivatives import numerical_gradient
                        dh = numerical_gradient(con['fun'], x_val)

                    if np.isscalar(h_val):
                        grad_val += 2 * mu * h_val * dh
                    else:
                        if dh.ndim == 1:
                            dh = dh.reshape(1, -1)
                        grad_val += 2 * mu * (dh.T @ h_val)

                # Add inequality constraint gradient contributions
                for con in ineq_constraints:
                    g_val = con['fun'](x_val)
                    if 'jac' in con:
                        dg = con['jac'](x_val)
                    else:
                        from ..utils.derivatives import numerical_gradient
                        dg = numerical_gradient(con['fun'], x_val)

                    if np.isscalar(g_val):
                        if g_val < 0:  # Active constraint
                            grad_val += -2 * mu * g_val * dg
                    else:
                        active = g_val < 0
                        if dg.ndim == 1:
                            dg = dg.reshape(1, -1)
                        grad_val += -2 * mu * (dg.T @ (active * g_val))

                return grad_val

        # Solve penalized problem
        inner_options = options.copy()
        inner_options['verbose'] = max(0, verbose - 1)  # Reduce verbosity for inner

        # Import here to avoid circular dependency
        from ..core.bfgs import bfgs_method
        from ..core.bounded_bfgs import bounded_bfgs

        if bounds is not None:
            result = bounded_bfgs(
                penalized_func, x, jac=penalized_jac,
                bounds=bounds, options=inner_options
            )
        else:
            result = bfgs_method(
                penalized_func, x, jac=penalized_jac,
                options=inner_options
            )

        x = result.x

        # Check constraint violations
        max_eq_viol = 0
        for con in eq_constraints:
            h_val = con['fun'](x)
            if np.isscalar(h_val):
                max_eq_viol = max(max_eq_viol, abs(h_val))
            else:
                max_eq_viol = max(max_eq_viol, np.max(np.abs(h_val)))

        max_ineq_viol = 0
        for con in ineq_constraints:
            g_val = con['fun'](x)
            if np.isscalar(g_val):
                max_ineq_viol = max(max_ineq_viol, max(0, -g_val))
            else:
                max_ineq_viol = max(max_ineq_viol, np.max(np.maximum(0, -g_val)))

        if verbose > 0:
            print(f"  Equality constraint violation: {max_eq_viol:.6e}")
            print(f"  Inequality constraint violation: {max_ineq_viol:.6e}")
            print(f"  Objective value: {func(x):.6e}")

        # Check convergence
        tol_constraint = options.get('tol_constraint', 1e-6)
        if max_eq_viol < tol_constraint and max_ineq_viol < tol_constraint:
            if verbose > 0:
                print(f"\nConstraints satisfied to tolerance {tol_constraint:.2e}")
            result.success = True
            result.message = "Penalty method converged: constraints satisfied"
            return result

        # Increase penalty parameter
        mu *= penalty_increase

    # Max outer iterations reached
    result.success = False
    result.message = f"Penalty method: maximum outer iterations ({max_outer}) reached"
    return result
