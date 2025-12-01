"""
Stochastic gridworld environment for reinforcement learning.
"""

import numpy as np
from typing import Tuple, List, Optional, Dict


class GridWorldEnv:
    """
    5x5 Stochastic GridWorld Environment.

    The agent navigates a grid with stochastic transitions:
    - 0.8 probability of moving in the intended direction
    - 0.1 probability of drifting left (perpendicular)
    - 0.1 probability of drifting right (perpendicular)

    Grid layout:
    - Start: (0, 0)
    - Goal: (4, 4)
    - Obstacles: (2, 2), (1, 3)
    - Penalties: (3, 1), (0, 3)
    """

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize gridworld environment.

        Args:
            seed: Random seed for reproducibility
        """
        self.grid_size = 5
        self.max_steps = 50

        # Define special cells
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.obstacles = [(1, 2), (2, 1)]
        self.penalties = [(3, 3), (3, 0)]

        # Rewards
        self.goal_reward = 10.0
        self.penalty_reward = -5.0
        self.step_cost = -0.1

        # Transition probabilities
        self.prob_intended = 0.8
        self.prob_drift = 0.1

        # Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
        self.action_space = 4
        self.action_names = ['UP', 'RIGHT', 'DOWN', 'LEFT']

        if seed is not None:
            np.random.seed(seed)

        self.reset()

    def reset(self) -> int:
        """
        Reset environment to initial state.

        Returns:
            state: Initial state index
        """
        # TODO: Initialize agent position to start_pos
        # TODO: Reset step counter
        # TODO: Set done flag to False
        # TODO: Return state index (use _pos_to_state)
        self.agent_pos = self.start_pos
        self.steps = 0
        # Episode not finished
        self.done = False
        # Return state index
        return self._pos_to_state(self.agent_pos)

    def step(self, action: int) -> Tuple[int, float, bool, Dict]:
        """
        Execute action in environment.

        Args:
            action: Action index (0-3)

        Returns:
            next_state: Next state index
            reward: Reward received
            done: Whether episode terminated
            info: Additional information
        """
        # TODO: Check if episode already done
        # TODO: Get next position based on stochastic transitions
        # TODO: Calculate reward (use _calculate_reward helper)
        # TODO: Update position and step count
        # TODO: Check termination conditions
        # TODO: Return (next_state, reward, done, info)
        if action < 0 or action >= self.action_space:
            raise ValueError(f"Invalid action {action}")
        if self.done:
            state = self._pos_to_state(self.agent_pos)
            return state, 0.0, True, {"info": "episode already finished"}
        transitions = self._get_next_positions(self.agent_pos, action)
        positions = [p for (p, _) in transitions]
        probs = [pr for (_, pr) in transitions]
        idx = np.random.choice(len(positions), p=probs)
        next_pos = positions[idx]
        reward = self._calculate_reward(next_pos)

        # Update env state
        self.agent_pos = next_pos
        self.steps += 1

        # Check termination conditions
        if next_pos == self.goal_pos or self.steps >= self.max_steps:
            self.done = True
        else:
            self.done = False

        next_state = self._pos_to_state(self.agent_pos)
        info = {
            "position": self.agent_pos,
            "steps": self.steps,
        }
        return next_state, reward, self.done, info

    def get_transition_prob(self, state: int, action: int) -> Dict[int, float]:
        """
        Get transition probabilities P(s'|s,a).

        Args:
            state: Current state index
            action: Action index

        Returns:
            Dictionary mapping next_state -> probability
        """
        # TODO: Convert state to position
        # TODO: For given action, compute all possible next positions
        #       considering stochastic transitions
        # TODO: Handle boundary and obstacle collisions
        # TODO: Return probability distribution over next states
        pos = self._state_to_pos(state)
        transitions = self._get_next_positions(pos, action)

        probs: Dict[int, float] = {}
        for next_pos, p in transitions:
            next_state = self._pos_to_state(next_pos)
            probs[next_state] = probs.get(next_state, 0.0) + p
        return probs

    def get_reward(self, state: int, action: int, next_state: int) -> float:
        """
        Get reward for transition.

        Args:
            state: Current state index
            action: Action taken
            next_state: Resulting state

        Returns:
            Reward value
        """
        # TODO: Convert next_state to position
        # TODO: Check if goal reached (+10)
        # TODO: Check if penalty cell (-5)
        # TODO: Otherwise return step cost (-0.1)
        next_pos = self._state_to_pos(next_state)
        return self._calculate_reward(next_pos)

    def is_terminal(self, state: int) -> bool:
        """
        Check if state is terminal.

        Args:
            state: State index

        Returns:
            True if terminal state
        """
        # TODO: Convert state to position
        # TODO: Return True if position equals goal_pos
        pos = self._state_to_pos(state)
        return pos == self.goal_pos

    def _pos_to_state(self, pos: Tuple[int, int]) -> int:
        """
        Convert grid position to state index.

        Args:
            pos: (row, col) position

        Returns:
            State index (0-24)
        """
        # TODO: Convert 2D position to 1D state index
        # State = row * grid_size + col
        r, c = pos
        return r * self.grid_size + c

    def _state_to_pos(self, state: int) -> Tuple[int, int]:
        """
        Convert state index to grid position.

        Args:
            state: State index

        Returns:
            (row, col) position
        """
        # TODO: Convert 1D state index to 2D position
        row = state // self.grid_size
        col = state % self.grid_size
        return (row, col)

    def _is_valid_pos(self, pos: Tuple[int, int]) -> bool:
        """
        Check if position is valid (in bounds and not obstacle).

        Args:
            pos: (row, col) position

        Returns:
            True if valid position
        """
        # TODO: Check if position is within grid bounds
        # TODO: Check if position is not an obstacle
        r, c = pos
        if r < 0 or r >= self.grid_size or c < 0 or c >= self.grid_size:
            return False
        if pos in self.obstacles:
            return False
        return True

    def _get_next_positions(self, pos: Tuple[int, int], action: int) -> List[Tuple[Tuple[int, int], float]]:
        """
        Get possible next positions and probabilities for stochastic transition.

        Args:
            pos: Current position
            action: Action to take

        Returns:
            List of (next_position, probability) tuples
        """
        # TODO: Define action effects (deltas for UP, RIGHT, DOWN, LEFT)
        # TODO: Get intended direction and perpendicular directions
        # TODO: For each possible outcome (intended, drift left, drift right):
        #       - Calculate next position
        #       - If invalid, stay in current position
        #       - Add (position, probability) to list
        # TODO: Merge probabilities for same positions

        deltas = {
            0: (-1, 0),  # UP
            1: (0, 1),  # RIGHT
            2: (1, 0),  # DOWN
            3: (0, -1),  # LEFT
        }
        left_of = {
            0: 3,  # facing UP -> left is LEFT
            1: 0,  # facing RIGHT -> left is UP
            2: 1,  # facing DOWN -> left is RIGHT
            3: 2,  # facing LEFT -> left is DOWN
        }
        right_of = {
            0: 1,  # facing UP -> right is RIGHT
            1: 2,  # facing RIGHT -> right is DOWN
            2: 3,  # facing DOWN -> right is LEFT
            3: 0,  # facing LEFT -> right is UP
        }

        main_action = action
        left_action = left_of[action]
        right_action = right_of[action]

        candidates = [
            (main_action, self.prob_intended),
            (left_action, self.prob_drift),
            (right_action, self.prob_drift),
        ]

        r, c = pos
        prob_map: Dict[Tuple[int, int], float] = {}

        for a, p in candidates:
            dr, dc = deltas[a]
            nr, nc = r + dr, c + dc
            new_pos = (nr, nc)
            # If invalid (out of bounds or obstacle), stay in place
            if not self._is_valid_pos(new_pos):
                new_pos = pos
            prob_map[new_pos] = prob_map.get(new_pos, 0.0) + p

        # Convert to list
        return list(prob_map.items())

    def _calculate_reward(self, pos: Tuple[int, int]) -> float:
        """
        Calculate reward for entering a position.

        Args:
            pos: Position entered

        Returns:
            Reward value
        """
        # TODO: Check if position is goal (+10)
        # TODO: Check if position is penalty (-5)
        # TODO: Otherwise return step cost (-0.1)
        if pos == self.goal_pos:
            return self.goal_reward
        if pos in self.penalties:
            return self.penalty_reward
        return self.step_cost

    def render(self, value_function: Optional[np.ndarray] = None) -> None:
        """
        Render current state of environment.

        Args:
            value_function: Optional value function to display
        """
        # TODO: Create visual representation of grid
        # TODO: Mark current position, goal, obstacles, penalties
        # TODO: If value_function provided, show as heatmap

        grid_chars = []
        for r in range(self.grid_size):
            row_chars = []
            for c in range(self.grid_size):
                pos = (r, c)
                if pos == self.agent_pos:
                    ch = 'A'   # agent
                elif pos == self.goal_pos:
                    ch = 'G'   # goal
                elif pos in self.obstacles:
                    ch = 'X'   # obstacle
                elif pos in self.penalties:
                    ch = 'P'   # penalty
                else:
                    ch = '.'   # empty
                row_chars.append(ch)
            grid_chars.append(' '.join(row_chars))

        print("Grid:")
        for row in grid_chars:
            print(row)

        if value_function is not None:
            print("\nValue function:")
            vf = value_function.reshape(self.grid_size, self.grid_size)
            with np.printoptions(precision=2, suppress=True):
                print(vf)