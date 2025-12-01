"""
Experience replay buffer for multi-agent DQN training.
"""

import numpy as np
import random
from typing import Tuple, List, Optional
from collections import deque


class ReplayBuffer:
    """
    Experience replay buffer for storing and sampling transitions.

    Stores joint experiences from both agents for coordinated learning.
    """

    def __init__(self, capacity: int = 10000, seed: Optional[int] = None):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of transitions to store
            seed: Random seed for sampling
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def push(self, state_A: np.ndarray, state_B: np.ndarray,
             action_A: int, action_B: int,
             comm_A: float, comm_B: float,
             reward: float,
             next_state_A: np.ndarray, next_state_B: np.ndarray,
             done: bool) -> None:
        """
        Store a transition in the buffer.

        Args:
            state_A: Agent A's observation
            state_B: Agent B's observation
            action_A: Agent A's action
            action_B: Agent B's action
            comm_A: Communication from A to B
            comm_B: Communication from B to A
            reward: Shared reward
            next_state_A: Agent A's next observation
            next_state_B: Agent B's next observation
            done: Whether episode terminated
        """
        # TODO: Create transition tuple
        # TODO: Add to buffer (automatic removal of oldest if at capacity)
        transition = (
            np.array(state_A, copy=True),
            np.array(state_B, copy=True),
            int(action_A),
            int(action_B),
            float(comm_A),
            float(comm_B),
            float(reward),
            np.array(next_state_A, copy=True),
            np.array(next_state_B, copy=True),
            bool(done),
        )
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> Tuple:
        """
        Sample a batch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Batch of transitions as separate arrays for each component
        """
        # TODO: Sample batch_size transitions randomly
        # TODO: Separate components into individual arrays
        # TODO: Convert to appropriate numpy arrays
        # TODO: Return tuple of arrays

        batch = random.sample(self.buffer, batch_size)

        (states_A, states_B,
         actions_A, actions_B,
         comms_A, comms_B,
         rewards,
         next_states_A, next_states_B,
         dones) = zip(*batch)

        states_A = np.stack(states_A, axis=0).astype(np.float32)
        states_B = np.stack(states_B, axis=0).astype(np.float32)
        next_states_A = np.stack(next_states_A, axis=0).astype(np.float32)
        next_states_B = np.stack(next_states_B, axis=0).astype(np.float32)

        actions_A = np.array(actions_A, dtype=np.int64)
        actions_B = np.array(actions_B, dtype=np.int64)
        comms_A = np.array(comms_A, dtype=np.float32)
        comms_B = np.array(comms_B, dtype=np.float32)
        rewards = np.array(rewards, dtype=np.float32)
        dones = np.array(dones, dtype=bool)

        return (states_A, states_B,
                actions_A, actions_B,
                comms_A, comms_B,
                rewards,
                next_states_A, next_states_B,
                dones)

    def __len__(self) -> int:
        """
        Get current size of buffer.

        Returns:
            Number of transitions in buffer
        """
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """
    Prioritized experience replay for importance sampling.

    Samples transitions based on TD-error magnitude.
    """

    def __init__(self, capacity: int = 10000, alpha: float = 0.6,
                 beta_start: float = 0.4, beta_steps: int = 100000,
                 seed: Optional[int] = None):
        """
        Initialize prioritized replay buffer.

        Args:
            capacity: Maximum number of transitions
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta_start: Initial importance sampling weight
            beta_steps: Steps to anneal beta to 1.0
            seed: Random seed
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta_start
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.frame = 1

        # TODO: Initialize data storage
        # TODO: Initialize priority tree (sum-tree or similar)
        # TODO: Set random seed if provided

        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.beta = beta_start
        self.frame = 1  # 用来更新 beta

        self.buffer: List = []
        self.priorities: List[float] = []
        self.pos = 0  # 环形写入指针

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    def __len__(self) -> int:
        return len(self.buffer)

    def push(self, state_A: np.ndarray, state_B: np.ndarray,
             action_A: int, action_B: int,
             comm_A: float, comm_B: float,
             reward: float,
             next_state_A: np.ndarray, next_state_B: np.ndarray,
             done: bool) -> None:
        """
        Store transition with maximum priority.

        New transitions get maximum priority to ensure they're sampled at least once.
        """
        # TODO: Store transition
        # TODO: Assign maximum priority to new transition

        transition = (
            np.array(state_A, copy=True),
            np.array(state_B, copy=True),
            int(action_A),
            int(action_B),
            float(comm_A),
            float(comm_B),
            float(reward),
            np.array(next_state_A, copy=True),
            np.array(next_state_B, copy=True),
            bool(done),
        )

        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
            max_prio = max(self.priorities) if self.priorities else 1.0
            self.priorities.append(max_prio)
        else:
            self.buffer[self.pos] = transition
            max_prio = max(self.priorities) if self.priorities else 1.0
            self.priorities[self.pos] = max_prio
            self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int) -> Tuple:
        """
        Sample batch with prioritization.

        Returns:
            transitions: Batch of transitions (tuple of 10 arrays)
            weights: Importance sampling weights, shape (batch_size,)
            indices: Indices for updating priorities
        """
        assert len(self.buffer) > 0, "Cannot sample from empty buffer"
        N = len(self.buffer)

        # Anneal beta
        self.beta = min(
            1.0,
            self.beta_start + (1.0 - self.beta_start) * self.frame / self.beta_steps
        )
        self.frame += 1

        # Compute sampling probabilities
        prios = np.array(self.priorities[:N], dtype=np.float32)
        prios = np.maximum(prios, 1e-6)  # avoid zeros
        probs = prios ** self.alpha
        probs /= probs.sum()

        # Sample indices according to probs
        indices = np.random.choice(N, batch_size, p=probs)
        batch = [self.buffer[idx] for idx in indices]

        # Importance sampling weights: w_i ∝ (1 / (N * P(i)))^beta
        weights = (N * probs[indices]) ** (-self.beta)
        weights /= weights.max()  # normalize to [0, 1]

        (states_A, states_B,
         actions_A, actions_B,
         comms_A, comms_B,
         rewards,
         next_states_A, next_states_B,
         dones) = zip(*batch)

        states_A = np.stack(states_A, axis=0).astype(np.float32)
        states_B = np.stack(states_B, axis=0).astype(np.float32)
        next_states_A = np.stack(next_states_A, axis=0).astype(np.float32)
        next_states_B = np.stack(next_states_B, axis=0).astype(np.float32)

        actions_A = np.array(actions_A, dtype=np.int64)
        actions_B = np.array(actions_B, dtype=np.int64)
        comms_A = np.array(comms_A, dtype=np.float32)
        comms_B = np.array(comms_B, dtype=np.float32)
        rewards = np.array(rewards, dtype=np.float32)
        dones = np.array(dones, dtype=bool)
        weights = np.array(weights, dtype=np.float32)

        batch_tuple = (
            states_A, states_B,
            actions_A, actions_B,
            comms_A, comms_B,
            rewards,
            next_states_A, next_states_B,
            dones,
        )

        # 满足 test: 返回 (batch, weights, indices)
        return batch_tuple, weights, indices

    def update_priorities(self, indices: List[int], priorities: np.ndarray) -> None:
        """
        Update priorities for sampled transitions.

        Args:
            indices: Indices of transitions to update
            priorities: New priority values (typically TD-errors)
        """
        # TODO: Update priorities for given indices
        # TODO: Apply alpha exponent for prioritization

        priorities = np.asarray(priorities, dtype=np.float32)
        for idx, prio in zip(indices, priorities):
            prio = float(max(prio, 1e-6))
            self.priorities[idx] = prio