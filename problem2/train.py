"""
Training script for multi-agent DQN with communication.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import argparse
import json
import os
from typing import Tuple, Optional

from multi_agent_env import MultiAgentEnv
from models import AgentDQN
from replay_buffer import ReplayBuffer


def apply_observation_mask(obs: np.ndarray, mode: str) -> np.ndarray:
    """
    Apply masking to observation based on ablation mode.

    Args:
        obs: 11-dimensional observation vector (or batch of them)
        mode: One of 'independent', 'comm', 'full'

    Returns:
        Masked observation
    """
    obs = np.asarray(obs, dtype=np.float32)
    masked = obs.copy()

    if mode == 'independent':
        # No communication, no distance
        masked[..., 9] = 0.0
        masked[..., 10] = 0.0
    elif mode == 'comm':
        # Only communication, no distance
        masked[..., 10] = 0.0
    elif mode == 'full':
        # No masking
        pass
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return masked


class MultiAgentTrainer:
    """
    Trainer for multi-agent DQN system.

    Handles training loop, exploration, and network updates.
    """

    def __init__(self, env: MultiAgentEnv, args):
        """
        Initialize trainer.

        Args:
            env: Multi-agent environment
            args: Training arguments
        """
        self.env = env
        self.args = args

        # Use CPU for small networks
        self.device = torch.device("cpu")

        # Observation and action dimensions
        self.obs_dim = 11
        self.num_actions = 5

        # Networks for both agents
        self.network_A = AgentDQN(
            input_dim=self.obs_dim,
            hidden_dim=args.hidden_dim,
            num_actions=self.num_actions
        ).to(self.device)

        self.network_B = AgentDQN(
            input_dim=self.obs_dim,
            hidden_dim=args.hidden_dim,
            num_actions=self.num_actions
        ).to(self.device)

        # Target networks
        self.target_A = AgentDQN(
            input_dim=self.obs_dim,
            hidden_dim=args.hidden_dim,
            num_actions=self.num_actions
        ).to(self.device)
        self.target_B = AgentDQN(
            input_dim=self.obs_dim,
            hidden_dim=args.hidden_dim,
            num_actions=self.num_actions
        ).to(self.device)

        self.target_A.load_state_dict(self.network_A.state_dict())
        self.target_B.load_state_dict(self.network_B.state_dict())
        self.target_A.eval()
        self.target_B.eval()

        # Optimizers
        self.optimizer_A = optim.Adam(self.network_A.parameters(), lr=args.lr)
        self.optimizer_B = optim.Adam(self.network_B.parameters(), lr=args.lr)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=100000)

        # Epsilon for exploration
        self.epsilon = args.epsilon_start

        # Global step for target network update
        self.global_step = 0

    def select_action(self, state: np.ndarray, network: nn.Module,
                      epsilon: float) -> Tuple[int, float]:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Agent observation (11-dimensional)
            network: Agent's DQN
            epsilon: Exploration probability

        Returns:
            action: Selected movement action
            comm_signal: Communication signal (scalar float)
        """
        masked_state = apply_observation_mask(state, self.args.mode)
        state_tensor = torch.from_numpy(masked_state).float().unsqueeze(0).to(self.device)

        network.eval()
        with torch.no_grad():
            q_values, comm = network(state_tensor)

        comm_signal = float(comm.squeeze().cpu().item())

        # Epsilon-greedy for movement action
        if np.random.rand() < epsilon:
            action = np.random.randint(self.num_actions)
        else:
            action = int(q_values.argmax(dim=1).item())

        return action, comm_signal

    def update_networks(self, batch_size: int) -> float:
        """
        Sample batch and update both agent networks.

        Args:
            batch_size: Size of training batch

        Returns:
            loss: Combined loss value
        """
        if len(self.replay_buffer) < max(batch_size, self.args.warmup):
            return 0.0

        (states_A, states_B,
         actions_A, actions_B,
         comms_A, comms_B,
         rewards,
         next_states_A, next_states_B,
         dones) = self.replay_buffer.sample(batch_size)

        # Apply observation masking（根据 mode）
        states_A = apply_observation_mask(states_A, self.args.mode)
        states_B = apply_observation_mask(states_B, self.args.mode)
        next_states_A = apply_observation_mask(next_states_A, self.args.mode)
        next_states_B = apply_observation_mask(next_states_B, self.args.mode)

        # Convert to tensors
        states_A = torch.from_numpy(states_A).float().to(self.device)
        states_B = torch.from_numpy(states_B).float().to(self.device)
        next_states_A = torch.from_numpy(next_states_A).float().to(self.device)
        next_states_B = torch.from_numpy(next_states_B).float().to(self.device)

        actions_A = torch.from_numpy(actions_A).long().to(self.device)
        actions_B = torch.from_numpy(actions_B).long().to(self.device)

        rewards = torch.from_numpy(rewards).float().to(self.device)           # [B]
        dones = torch.from_numpy(dones.astype(np.float32)).float().to(self.device)  # [B]

        self.network_A.train()
        self.network_B.train()

        # Current Q-values
        q_A, _ = self.network_A(states_A)  # [B, num_actions]
        q_B, _ = self.network_B(states_B)

        q_sa_A = q_A.gather(1, actions_A.unsqueeze(1)).squeeze(1)  # [B]
        q_sa_B = q_B.gather(1, actions_B.unsqueeze(1)).squeeze(1)

        # Target Q-values
        with torch.no_grad():
            q_next_A, _ = self.target_A(next_states_A)
            q_next_B, _ = self.target_B(next_states_B)

            max_q_next_A = q_next_A.max(dim=1).values  # [B]
            max_q_next_B = q_next_B.max(dim=1).values

            target_A = rewards + self.args.gamma * (1.0 - dones) * max_q_next_A
            target_B = rewards + self.args.gamma * (1.0 - dones) * max_q_next_B

        loss_A = F.mse_loss(q_sa_A, target_A)
        loss_B = F.mse_loss(q_sa_B, target_B)
        loss = loss_A + loss_B

        self.optimizer_A.zero_grad()
        self.optimizer_B.zero_grad()
        loss.backward()

        # Optional gradient clipping
        if self.args.max_grad_norm > 0:
            nn.utils.clip_grad_norm_(self.network_A.parameters(), self.args.max_grad_norm)
            nn.utils.clip_grad_norm_(self.network_B.parameters(), self.args.max_grad_norm)

        self.optimizer_A.step()
        self.optimizer_B.step()

        # Step counter & target network update (按 step)
        self.global_step += 1
        if self.global_step % self.args.target_update == 0:
            self.target_A.load_state_dict(self.network_A.state_dict())
            self.target_B.load_state_dict(self.network_B.state_dict())

        return float(loss.item())

    def train_episode(self) -> Tuple[float, bool]:
        """
        Run one training episode.

        Returns:
            episode_reward: Total reward for episode
            success: Whether agents reached target
        """
        obs_A, obs_B = self.env.reset()
        episode_reward = 0.0
        success = False

        for _ in range(self.args.max_steps):
            action_A, comm_A = self.select_action(obs_A, self.network_A, self.epsilon)
            action_B, comm_B = self.select_action(obs_B, self.network_B, self.epsilon)

            # 可选：忽略 communication 做 sanity check
            if self.args.disable_comm:
                env_comm_A = 0.0
                env_comm_B = 0.0
            else:
                env_comm_A = comm_A
                env_comm_B = comm_B

            (next_obs_A, next_obs_B), reward, done = self.env.step(
                action_A, action_B, env_comm_A, env_comm_B
            )

            episode_reward += reward
            # 这里的 success 定义依赖你的 env 设计
            if reward >= 10.0:
                success = True

            self.replay_buffer.push(
                obs_A, obs_B,
                action_A, action_B,
                comm_A, comm_B,
                reward,
                next_obs_A, next_obs_B,
                done
            )

            # 更新网络
            _ = self.update_networks(self.args.batch_size)

            obs_A, obs_B = next_obs_A, next_obs_B

            if done:
                break

        return episode_reward, success

    def train(self) -> Tuple[list, list]:
        """
        Main training loop.

        Returns:
            rewards_log: list of episode returns
            success_log: list of 0/1 success flags
        """
        # Create results directories
        results_dir = "results"
        checkpoints_dir = os.path.join(results_dir, "checkpoints")
        os.makedirs(results_dir, exist_ok=True)
        os.makedirs(checkpoints_dir, exist_ok=True)

        rewards_log = []
        success_log = []

        for ep in range(1, self.args.num_episodes + 1):
            ep_reward, success = self.train_episode()
            rewards_log.append(ep_reward)
            success_log.append(1.0 if success else 0.0)

            # Epsilon decay (稍微慢一点)
            self.epsilon = max(
                self.args.epsilon_end,
                self.epsilon * self.args.epsilon_decay
            )

            # Logging
            if ep % 50 == 0:
                mean_reward = np.mean(rewards_log[-50:])
                mean_success = np.mean(success_log[-50:])
                print(f"[Mode {self.args.mode}] "
                      f"[Episode {ep}/{self.args.num_episodes}] "
                      f"Reward(avg50)={mean_reward:.2f}, "
                      f"Success(avg50)={mean_success:.2f}, "
                      f"Epsilon={self.epsilon:.3f}, "
                      f"Buffer={len(self.replay_buffer)}")

            # Save checkpoints
            if ep % self.args.save_freq == 0:
                ckpt_A = os.path.join(
                    checkpoints_dir,
                    f"agentA_ep{ep}_mode_{self.args.mode}.pth"
                )
                ckpt_B = os.path.join(
                    checkpoints_dir,
                    f"agentB_ep{ep}_mode_{self.args.mode}.pth"
                )
                torch.save(self.network_A.state_dict(), ckpt_A)
                torch.save(self.network_B.state_dict(), ckpt_B)

        # Save TorchScript models
        agent_models_dir = os.path.join(results_dir, "agent_models")
        os.makedirs(agent_models_dir, exist_ok=True)

        scripted_A = torch.jit.script(self.network_A.cpu())
        scripted_B = torch.jit.script(self.network_B.cpu())

        scripted_A.save(os.path.join(
            agent_models_dir, f"dqn_agentA_{self.args.mode}.pt"
        ))
        scripted_B.save(os.path.join(
            agent_models_dir, f"dqn_agentB_{self.args.mode}.pt"
        ))

        # 把训练过程的 log 存成 json，给 evaluate_multi_agent.py 用
        train_stats = {
            "mode": self.args.mode,
            "num_episodes": self.args.num_episodes,
            "rewards": rewards_log,
            "successes": success_log,
            "args": vars(self.args),
        }
        train_stats_path = os.path.join(
            results_dir, f"train_stats_{self.args.mode}.json"
        )
        with open(train_stats_path, "w") as f:
            json.dump(train_stats, f, indent=2)

        return rewards_log, success_log

    def evaluate(self, num_episodes: int = 10) -> Tuple[float, float]:
        """
        Evaluate current policy.

        Args:
            num_episodes: Number of evaluation episodes

        Returns:
            mean_reward: Average reward
            success_rate: Fraction of successful episodes
        """
        self.network_A.eval()
        self.network_B.eval()

        rewards = []
        successes = []

        for _ in range(num_episodes):
            obs_A, obs_B = self.env.reset()
            ep_reward = 0.0
            success = False

            for _ in range(self.args.max_steps):
                action_A, comm_A = self.select_action(obs_A, self.network_A, epsilon=0.0)
                action_B, comm_B = self.select_action(obs_B, self.network_B, epsilon=0.0)

                if self.args.disable_comm:
                    env_comm_A = 0.0
                    env_comm_B = 0.0
                else:
                    env_comm_A = comm_A
                    env_comm_B = comm_B

                (next_obs_A, next_obs_B), reward, done = self.env.step(
                    action_A, action_B, env_comm_A, env_comm_B
                )

                ep_reward += reward
                if reward >= 10.0:
                    success = True

                obs_A, obs_B = next_obs_A, next_obs_B

                if done:
                    break

            rewards.append(ep_reward)
            successes.append(1.0 if success else 0.0)

        mean_reward = float(np.mean(rewards))
        success_rate = float(np.mean(successes))
        return mean_reward, success_rate


def main():
    """
    Parse arguments and run training for a single mode.

    Typical usage:
        python train_multi_agent.py --mode independent
        python train_multi_agent.py --mode comm
        python train_multi_agent.py --mode full
    """
    parser = argparse.ArgumentParser(description='Train Multi-Agent DQN')

    # Environment parameters
    parser.add_argument('--grid_size', type=int, nargs=2, default=[10, 10],
                        help='Grid dimensions')
    parser.add_argument('--max_steps', type=int, default=50,
                        help='Maximum steps per episode')

    # Training parameters
    parser.add_argument('--num_episodes', type=int, default=5000,
                        help='Number of training episodes')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='Discount factor')
    parser.add_argument('--warmup', type=int, default=1000,
                        help='Number of transitions before starting updates')

    # Exploration parameters
    parser.add_argument('--epsilon_start', type=float, default=1.0,
                        help='Initial exploration rate')
    parser.add_argument('--epsilon_end', type=float, default=0.05,
                        help='Final exploration rate')
    parser.add_argument('--epsilon_decay', type=float, default=0.999,
                        help='Epsilon multiplicative decay per episode')

    # Network parameters
    parser.add_argument('--hidden_dim', type=int, default=64,
                        help='Hidden layer size')
    parser.add_argument('--target_update', type=int, default=1000,
                        help='Target network update frequency (in steps)')
    parser.add_argument('--max_grad_norm', type=float, default=10.0,
                        help='Max gradient norm for clipping (0 to disable)')

    # Ablation study mode
    parser.add_argument('--mode', type=str, default='full',
                        choices=['independent', 'comm', 'full'],
                        help='Information mode: independent (mask comm+dist), '
                             'comm (mask dist only), full (no masking)')

    # Communication toggle (debug / ablation)
    parser.add_argument('--disable_comm', action='store_true',
                        help='If set, do not pass learned communication '
                             'to environment (use zero comm).')

    # Other parameters
    parser.add_argument('--seed', type=int, default=641,
                        help='Random seed')
    parser.add_argument('--save_freq', type=int, default=500,
                        help='Model save frequency (in episodes)')

    args = parser.parse_args()

    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Create environment
    env = MultiAgentEnv(
        grid_size=tuple(args.grid_size),
        max_steps=args.max_steps,
        seed=args.seed
    )

    # Create trainer
    trainer = MultiAgentTrainer(env, args)

    # Run training (single mode)
    trainer.train()

    # Run evaluation and保存 eval 结果供 evaluate_multi_agent.py 使用
    mean_reward, success_rate = trainer.evaluate(num_episodes=50)
    print(f"[Mode {args.mode}] Final evaluation: "
          f"mean_reward={mean_reward:.2f}, success_rate={success_rate:.2f}")

    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    eval_stats = {
        "mode": args.mode,
        "eval_episodes": 50,
        "mean_reward": mean_reward,
        "success_rate": success_rate,
        "args": vars(args),
    }
    eval_stats_path = os.path.join(
        results_dir, f"eval_stats_{args.mode}.json"
    )
    with open(eval_stats_path, "w") as f:
        json.dump(eval_stats, f, indent=2)


if __name__ == '__main__':
    main()
