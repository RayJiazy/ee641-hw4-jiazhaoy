"""
Value Iteration algorithm for solving MDPs.
"""

import numpy as np
from typing import Tuple
from environment import GridWorldEnv


class ValueIteration:
    """
    Value Iteration solver for gridworld MDP.

    Computes optimal state-value function V* using dynamic programming.
    """

    def __init__(self, env: GridWorldEnv, gamma: float = 0.95, epsilon: float = 1e-4):
        """
        Initialize Value Iteration solver.

        Args:
            env: GridWorld environment
            gamma: Discount factor
            epsilon: Convergence threshold
        """
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_states = env.grid_size ** 2
        self.n_actions = env.action_space

    def solve(self, max_iterations: int = 1000) -> Tuple[np.ndarray, int]:
        """
        Run value iteration until convergence.

        Args:
            max_iterations: Maximum number of iterations

        Returns:
            values: Converged value function V(s)
            n_iterations: Number of iterations until convergence
        """
        # Initialize value function V(s) = 0
        values = np.zeros(self.n_states, dtype=np.float32)

        for it in range(1, max_iterations + 1):
            new_values = np.zeros_like(values)

            for s in range(self.n_states):
                new_values[s] = self.bellman_backup(s, values)

            # Check convergence: max_s |V_new(s) - V_old(s)|
            delta = np.max(np.abs(new_values - values))
            values = new_values

            if delta < self.epsilon:
                return values, it

        # If not converged within max_iterations, return last estimate
        return values, max_iterations

    def compute_q_values(self, state: int, values: np.ndarray) -> np.ndarray:
        """
        Compute Q-values for all actions in a given state, using current V.

        Args:
            state: State index
            values: Current value function V(s)

        Returns:
            q_values: Array of Q(s,a) for each action
        """
        q_values = np.zeros(self.n_actions, dtype=np.float32)

        for a in range(self.n_actions):
            # Transition probabilities P(s'|s,a)
            trans = self.env.get_transition_prob(state, a)

            q_sa = 0.0
            for next_state, prob in trans.items():
                # Immediate reward R(s,a,s')
                r = self.env.get_reward(state, a, next_state)

                # Future value V(s')
                if self.env.is_terminal(next_state):
                    future = 0.0
                else:
                    future = values[next_state]

                q_sa += prob * (r + self.gamma * future)

            q_values[a] = q_sa

        return q_values

    def extract_policy(self, values: np.ndarray) -> np.ndarray:
        """
        Extract optimal policy from value function.

        Args:
            values: Optimal value function V*(s)

        Returns:
            policy: Array of optimal actions for each state
        """
        policy = np.zeros(self.n_states, dtype=np.int32)

        for s in range(self.n_states):
            if self.env.is_terminal(s):
                policy[s] = 0
                continue

            q_values = self.compute_q_values(s, values)
            best_action = int(np.argmax(q_values))
            policy[s] = best_action

        return policy

    def bellman_backup(self, state: int, values: np.ndarray) -> float:
        """
        Perform Bellman backup for a single state:

            V_new(s) = max_a sum_s' P(s'|s,a) [ R(s,a,s') + gamma * V(s') ]

        Args:
            state: State index
            values: Current value function V(s)

        Returns:
            Updated value V_new(s)
        """
        # Terminal state: by convention V*(terminal) = 0
        if self.env.is_terminal(state):
            return 0.0

        # Compute Q(s,a) for all a, then take max over a
        q_values = self.compute_q_values(state, values)
        return float(np.max(q_values))

    def compute_bellman_error(self, values: np.ndarray) -> float:
        """
        Compute Bellman error for current value function V:

            Bellman error = max_s | V(s) - T[V](s) |,
            where T[V](s) = max_a sum_s' P(s'|s,a) [R + gamma * V(s')].

        Args:
            values: Current value function

        Returns:
            Maximum Bellman error across all states
        """
        max_error = 0.0

        for s in range(self.n_states):
            target_v = self.bellman_backup(s, values)
            err = abs(target_v - values[s])
            if err > max_error:
                max_error = err

        return float(max_error)
