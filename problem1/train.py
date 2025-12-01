"""
Training script for Value Iteration and Q-Iteration.
"""

import numpy as np
import argparse
import json
import os
from environment import GridWorldEnv
from value_iteration import ValueIteration
from q_iteration import QIteration


def main():
    """
    Run both algorithms and save results.
    """
    parser = argparse.ArgumentParser(description='Train RL algorithms on GridWorld')
    parser.add_argument('--seed', type=int, default=641, help='Random seed')
    parser.add_argument('--gamma', type=float, default=0.95, help='Discount factor')
    parser.add_argument('--epsilon', type=float, default=1e-4, help='Convergence threshold')
    parser.add_argument('--max_iter', type=int, default=1000, help='Maximum iterations')
    args = parser.parse_args()

    # Create results directory
    os.makedirs('results', exist_ok=True)
    os.makedirs('results/visualizations', exist_ok=True)

    # TODO: Initialize environment with seed
    # TODO: Run Value Iteration
    #       - Create ValueIteration solver
    #       - Solve for optimal values
    #       - Extract policy
    #       - Save results
    # TODO: Run Q-Iteration
    #       - Create QIteration solver
    #       - Solve for optimal Q-values
    #       - Extract policy and values
    #       - Save results
    # TODO: Compare algorithms
    #       - Print convergence statistics
    #       - Check if policies match
    #       - Save comparison results
    env = GridWorldEnv(seed=args.seed)

    # ================================
    # Value Iteration
    # ================================
    vi = ValueIteration(env, gamma=args.gamma, epsilon=args.epsilon)
    V_vi, it_vi = vi.solve(max_iterations=args.max_iter)
    pi_vi = vi.extract_policy(V_vi)

    # Save VI results
    np.save('results/value_iteration_values.npy', V_vi)
    np.save('results/value_iteration_policy.npy', pi_vi)
    vi_meta = {
        "algorithm": "value_iteration",
        "iterations": int(it_vi),
        "gamma": args.gamma,
        "epsilon": args.epsilon,
    }
    with open('results/value_iteration_meta.json', 'w') as f:
        json.dump(vi_meta, f, indent=2)

    # ================================
    # Q-Iteration
    # ================================
    qi = QIteration(env, gamma=args.gamma, epsilon=args.epsilon)
    Q_qi, it_qi = qi.solve(max_iterations=args.max_iter)
    V_qi = qi.extract_values(Q_qi)
    pi_qi = qi.extract_policy(Q_qi)

    # Save QI results
    np.save('results/q_iteration_qvalues.npy', Q_qi)
    np.save('results/q_iteration_values.npy', V_qi)
    np.save('results/q_iteration_policy.npy', pi_qi)
    qi_meta = {
        "algorithm": "q_iteration",
        "iterations": int(it_qi),
        "gamma": args.gamma,
        "epsilon": args.epsilon,
    }
    with open('results/q_iteration_meta.json', 'w') as f:
        json.dump(qi_meta, f, indent=2)

    # ================================
    # Compare algorithms
    # ================================
    policies_match = bool(np.array_equal(pi_vi, pi_qi))
    value_max_diff = float(np.max(np.abs(V_vi - V_qi)))

    print("==== Value Iteration ====")
    print(f"Iterations: {it_vi}")
    print("==== Q-Iteration ====")
    print(f"Iterations: {it_qi}")
    print("==== Comparison ====")
    print(f"Policies match: {policies_match}")
    print(f"Max |V_vi - V_qi|: {value_max_diff:.6f}")

    comparison = {
        "gamma": args.gamma,
        "epsilon": args.epsilon,
        "max_iterations": args.max_iter,
        "value_iteration_iterations": int(it_vi),
        "q_iteration_iterations": int(it_qi),
        "policies_match": policies_match,
        "value_max_abs_diff": value_max_diff,
    }
    with open('results/comparison.json', 'w') as f:
        json.dump(comparison, f, indent=2)


if __name__ == '__main__':
    main()