"""
Multi-agent gridworld environment with partial observations and communication.
"""

import numpy as np
from typing import Tuple, Optional, List


class MultiAgentEnv:
    """
    Two-agent cooperative gridworld with partial observations.

    Agents must coordinate to simultaneously reach a target cell.
    Each agent observes a 3x3 local patch and exchanges communication signals.
    """

    def __init__(self, grid_size: Tuple[int, int] = (10, 10), obs_window: int = 3,
                 max_steps: int = 50, seed: Optional[int] = None):
        """
        Initialize multi-agent environment.

        Args:
            grid_size: Tuple defining grid dimensions (default 10x10)
            obs_window: Size of local observation window (must be odd, default 3)
            max_steps: Maximum steps per episode
            seed: Random seed for reproducibility
        """
        self.grid_size = grid_size
        self.obs_window = obs_window
        self.max_steps = max_steps

        if seed is not None:
            np.random.seed(seed)

        # Initialize grid components
        self._initialize_grid()

        # Agent state
        self.agent_positions = [None, None]
        self.comm_signals = [0.0, 0.0]
        self.step_count = 0

    def _initialize_grid(self) -> None:
        """
        Create grid with obstacles and target.

        Grid values:
        - 0: Free cell
        - 1: Obstacle
        - 2: Target
        """
        # TODO: Create empty grid of size grid_size
        # TODO: Randomly place up to 6 obstacles (avoiding corners)
        # TODO: Randomly place exactly 1 target cell
        # TODO: Store grid as self.grid

        H, W = self.grid_size
        # Empty grid
        self.grid = np.zeros((H, W), dtype=np.int32)

        # Randomly place up to 6 obstacles (avoiding corners)
        max_obstacles = 6
        n_obstacles = np.random.randint(0, max_obstacles + 1)

        # All non-corner positions
        all_cells = [(r, c) for r in range(H) for c in range(W)]
        corners = {(0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1)}
        cand_cells = [pos for pos in all_cells if pos not in corners]

        np.random.shuffle(cand_cells)
        placed = 0
        for r, c in cand_cells:
            if placed >= n_obstacles:
                break
            if self.grid[r, c] == 0:
                self.grid[r, c] = 1
                placed += 1

        # Randomly place exactly 1 target cell on a free cell
        free_positions = [(r, c) for r in range(H) for c in range(W) if self.grid[r, c] == 0]
        assert len(free_positions) > 0, "No free cells to place target."
        target_idx = np.random.choice(len(free_positions))
        self.target_pos = free_positions[target_idx]
        self.grid[self.target_pos[0], self.target_pos[1]] = 2

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Reset environment to initial state.

        Returns:
            obs_A: Observation for Agent A (11-dimensional vector)
            obs_B: Observation for Agent B (11-dimensional vector)

        Observation format:
        - Elements 0-8: Flattened 3x3 grid patch (row-major order)
        - Element 9: Communication signal from other agent
        - Element 10: Normalized L2 distance between agents
        """
        # TODO: Reset step counter
        # TODO: Randomly place both agents on free cells (not obstacles or target)
        # TODO: Initialize communication signals to 0.0
        # TODO: Generate observations for both agents
        # TODO: Return (obs_A, obs_B)

        self.step_count = 0

        # Find free cells (not obstacles and not target)
        free_cells = self._find_free_cells()
        assert len(free_cells) >= 2, "Need at least two free cells for two agents."

        # Sample two distinct starting positions
        idxs = np.random.choice(len(free_cells), size=2, replace=False)
        self.agent_positions[0] = free_cells[idxs[0]]
        self.agent_positions[1] = free_cells[idxs[1]]

        # Initialize communication signals to 0.0
        self.comm_signals = [0.0, 0.0]

        # Generate observations for both agents
        obs_A = self._get_observation(agent_idx=0)
        obs_B = self._get_observation(agent_idx=1)

        return obs_A, obs_B


    def step(self, action_A: int, action_B: int, comm_A: float, comm_B: float) -> \
            Tuple[Tuple[np.ndarray, np.ndarray], float, bool]:
        """
        Execute one environment step.

        Args:
            action_A: Agent A's movement action (0:Up, 1:Down, 2:Left, 3:Right, 4:Stay)
            action_B: Agent B's movement action
            comm_A: Communication signal from Agent A to B
            comm_B: Communication signal from Agent B to A

        Returns:
            observations: Tuple of (obs_A, obs_B), each 11-dimensional
            reward: +10 if both agents at target, +2 if one agent at target, -0.1 per step
            done: True if both agents at target or max steps reached
        """
        # TODO: Update agent positions based on actions
        #       - Check boundaries and obstacles
        #       - Invalid moves result in no position change
        # TODO: Store new communication signals for next observation
        # TODO: Check reward condition (both agents at target)
        # TODO: Update step count and check termination
        # TODO: Generate new observations with updated comm signals
        # TODO: Return ((obs_A, obs_B), reward, done)

        # Update positions based on actions
        pos_A = self.agent_positions[0]
        pos_B = self.agent_positions[1]

        new_pos_A = self._apply_action(pos_A, action_A)
        new_pos_B = self._apply_action(pos_B, action_B)

        self.agent_positions[0] = new_pos_A
        self.agent_positions[1] = new_pos_B

        # Store new communication signals (clipped to [0, 1])
        self.comm_signals[0] = float(np.clip(comm_A, 0.0, 1.0))
        self.comm_signals[1] = float(np.clip(comm_B, 0.0, 1.0))

        # Check reward condition
        at_target_A = (self.agent_positions[0] == self.target_pos)
        at_target_B = (self.agent_positions[1] == self.target_pos)

        if at_target_A and at_target_B:
            reward = 10.0
        elif at_target_A or at_target_B:
            reward = 2.0
        else:
            reward = -0.1

        # Update step count and check termination
        self.step_count += 1
        done = False
        if at_target_A and at_target_B:
            done = True
        if self.step_count >= self.max_steps:
            done = True

        # Generate new observations with updated comm signals
        obs_A = self._get_observation(agent_idx=0)
        obs_B = self._get_observation(agent_idx=1)

        return (obs_A, obs_B), reward, done

    def _get_observation(self, agent_idx: int) -> np.ndarray:
        """
        Extract local observation for an agent.

        Args:
            agent_idx: Agent index (0 for A, 1 for B)

        Returns:
            observation: 10-dimensional vector
        """
        # TODO: Get agent position
        # TODO: Extract 3x3 patch centered on agent
        #       - Cells outside grid should be -1
        #       - Use grid values (0: free, 1: obstacle, 2: target)
        # TODO: Flatten patch to 9 elements
        # TODO: Append communication signal from other agent
        # TODO: Return 10-dimensional observation
        H, W = self.grid_size
        pos = self.agent_positions[agent_idx]
        other_pos = self.agent_positions[1 - agent_idx]

        # Extract 3x3 patch centered on agent
        half = self.obs_window // 2
        patch = np.full((self.obs_window, self.obs_window), -1, dtype=np.int32)

        for dr in range(-half, half + 1):
            for dc in range(-half, half + 1):
                rr = pos[0] + dr
                cc = pos[1] + dc
                if 0 <= rr < H and 0 <= cc < W:
                    patch[dr + half, dc + half] = self.grid[rr, cc]

        patch_flat = patch.reshape(-1).astype(np.float32)  # length 9

        # Communication signal from the other agent
        comm_in = float(self.comm_signals[1 - agent_idx])

        # Normalized L2 distance between agents
        if other_pos is None:
            dist = 0.0
        else:
            dy = float(pos[0] - other_pos[0])
            dx = float(pos[1] - other_pos[1])
            l2 = np.sqrt(dx * dx + dy * dy)
            max_dist = np.sqrt(H * H + W * W)
            dist = float(l2 / max_dist)

        obs = np.concatenate(
            [patch_flat, np.array([comm_in, dist], dtype=np.float32)],
            axis=0,
        )
        assert obs.shape[0] == 11
        return obs

    def _is_valid_position(self, pos: Tuple[int, int]) -> bool:
        """
        Check if position is valid (in bounds and not obstacle).

        Args:
            pos: (row, col) position

        Returns:
            True if valid position
        """
        # TODO: Check if position is within grid bounds
        # TODO: Check if position is not an obstacle (grid value != 1)

        r, c = pos
        H, W = self.grid_size
        if not (0 <= r < H and 0 <= c < W):
            return False
        # Not an obstacle
        if self.grid[r, c] == 1:
            return False
        return True

    def _apply_action(self, pos: Tuple[int, int], action: int) -> Tuple[int, int]:
        """
        Apply movement action to position.

        Args:
            pos: Current position (row, col)
            action: Movement action (0-4)

        Returns:
            new_pos: Updated position (stays same if invalid)
        """
        # TODO: Map action to position delta
        #       0: Up (-1, 0)
        #       1: Down (+1, 0)
        #       2: Left (0, -1)
        #       3: Right (0, +1)
        #       4: Stay (0, 0)
        # TODO: Calculate new position
        # TODO: Return new position if valid, else return original position

        r, c = pos

        if action == 0:      # Up
            dr, dc = -1, 0
        elif action == 1:    # Down
            dr, dc = 1, 0
        elif action == 2:    # Left
            dr, dc = 0, -1
        elif action == 3:    # Right
            dr, dc = 0, 1
        elif action == 4:    # Stay
            dr, dc = 0, 0
        else:
            # Unknown action, do nothing
            dr, dc = 0, 0

        new_pos = (r + dr, c + dc)
        if self._is_valid_position(new_pos):
            return new_pos
        else:
            return pos

    def _find_free_cells(self) -> List[Tuple[int, int]]:
        """
        Find all free cells in the grid.

        Returns:
            List of (row, col) positions that are free
        """
        # TODO: Iterate through grid
        # TODO: Collect positions where grid value is 0 (free)
        # TODO: Return list of free positions

        H, W = self.grid_size
        free_positions: List[Tuple[int, int]] = []
        for r in range(H):
            for c in range(W):
                if self.grid[r, c] == 0:
                    free_positions.append((r, c))
        return free_positions

    def render(self) -> None:
        """
        Render current environment state.
        """
        # TODO: Create visual representation of grid
        # TODO: Show agent positions (A, B)
        # TODO: Show target (T)
        # TODO: Show obstacles (X)
        # TODO: Display current communication values
        H, W = self.grid_size
        # Start from grid representation
        render_grid = np.full((H, W), '.', dtype='<U2')
        for r in range(H):
            for c in range(W):
                if self.grid[r, c] == 1:
                    render_grid[r, c] = 'X'
                elif self.grid[r, c] == 2:
                    render_grid[r, c] = 'T'

        # Place agents
        if self.agent_positions[0] is not None:
            rA, cA = self.agent_positions[0]
            render_grid[rA, cA] = 'A'
        if self.agent_positions[1] is not None:
            rB, cB = self.agent_positions[1]
            # If both in same cell, mark as 'B' (just for display)
            render_grid[rB, cB] = 'B'

        print(f"Step: {self.step_count}")
        print("Grid:")
        for r in range(H):
            print(' '.join(render_grid[r, :]))
        print(f"Agent A comm: {self.comm_signals[0]:.3f}, Agent B comm: {self.comm_signals[1]:.3f}")
        print()