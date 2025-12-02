"""
Evaluation script for trained multi-agent models (CPU only).
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict
import json

from multi_agent_env import MultiAgentEnv
from models import AgentDQN


class MultiAgentEvaluator:
    """
    Evaluator for analyzing trained multi-agent policies.
    """

    def __init__(self, env: MultiAgentEnv, model_A: nn.Module, model_B: nn.Module,
                 mode: str = "full"):
        """
        Initialize evaluator.

        Args:
            env: Multi-agent environment
            model_A: Trained model for Agent A
            model_B: Trained model for Agent B
            mode: information mode ('independent', 'comm', 'full')
        """
        self.env = env
        self.model_A = model_A
        self.model_B = model_B
        self.mode = mode

        # CPU only
        self.device = torch.device("cpu")

        # Move models to device and set to evaluation mode
        self.model_A.to(self.device)
        self.model_B.to(self.device)
        self.model_A.eval()
        self.model_B.eval()

        self.obs_dim = 11
        self.num_actions = 5

    def _mask_obs(self, obs: np.ndarray) -> np.ndarray:
        """Apply same masking as training, based on mode."""
        obs = np.asarray(obs, dtype=np.float32)
        masked = obs.copy()
        if self.mode == "independent":
            masked[..., 9] = 0.0
            masked[..., 10] = 0.0
        elif self.mode == "comm":
            masked[..., 10] = 0.0
        elif self.mode == "full":
            pass
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        return masked

    def _select_greedy(self, obs: np.ndarray, model: nn.Module) -> Tuple[int, float]:
        """Greedy action selection (no exploration)."""
        masked = self._mask_obs(obs)
        x = torch.from_numpy(masked).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values, comm = model(x)
        action = int(q_values.argmax(dim=1).item())
        comm_scalar = float(comm.squeeze().cpu().item())
        return action, comm_scalar

    def run_episode(self, render: bool = False) -> Tuple[float, bool, Dict]:
        """
        Run single evaluation episode.

        Args:
            render: Whether to render environment

        Returns:
            reward: Episode reward
            success: Whether target was reached
            info: Episode statistics
        """
        obs_A, obs_B = self.env.reset()
        total_reward = 0.0
        success = False

        comm_A_hist: List[float] = []
        comm_B_hist: List[float] = []
        steps = 0

        while True:
            steps += 1
            action_A, comm_A = self._select_greedy(obs_A, self.model_A)
            action_B, comm_B = self._select_greedy(obs_B, self.model_B)

            (next_obs_A, next_obs_B), reward, done = self.env.step(
                action_A, action_B, comm_A, comm_B
            )

            total_reward += reward
            if reward >= 10.0:
                success = True

            comm_A_hist.append(comm_A)
            comm_B_hist.append(comm_B)

            obs_A, obs_B = next_obs_A, next_obs_B

            if render:
                self.env.render()

            if done or steps >= self.env.max_steps:
                break

        info = {
            "steps": steps,
            "comm_A": comm_A_hist,
            "comm_B": comm_B_hist,
        }
        return total_reward, success, info

    def evaluate_performance(self, num_episodes: int = 100) -> Dict:
        """
        Evaluate overall performance statistics.

        Returns:
            Statistics dictionary
        """
        rewards = []
        successes = []
        steps_list = []

        for _ in range(num_episodes):
            ep_reward, success, info = self.run_episode(render=False)
            rewards.append(ep_reward)
            successes.append(1.0 if success else 0.0)
            steps_list.append(info["steps"])

        rewards = np.array(rewards, dtype=np.float32)
        successes = np.array(successes, dtype=np.float32)
        steps_arr = np.array(steps_list, dtype=np.float32)

        # overall mean success
        overall_success = float(successes.mean())

        # Success(avg50): best average success over any window of 50 episodes
        window = min(50, len(successes))
        if window > 0:
            rolling = [
                successes[i - window + 1:i + 1].mean()
                for i in range(window - 1, len(successes))
            ]
            best_avg50 = float(max(rolling))
        else:
            best_avg50 = 0.0

        stats = {
            "num_episodes": num_episodes,
            "mean_reward": float(rewards.mean()),
            "std_reward": float(rewards.std()),
            "success_rate": overall_success,  # average over all episodes
            "best_success_avg50": best_avg50,  # your "Success(avg50)"
            "mean_steps": float(steps_arr.mean()),
            "std_steps": float(steps_arr.std()),
        }
        return stats

    def analyze_communication(self, num_episodes: int = 20) -> Dict:
        """
        Analyze emergent communication protocols.

        Returns:
            Communication analysis results
        """
        all_comm_A: List[float] = []
        all_comm_B: List[float] = []

        for _ in range(num_episodes):
            _, _, info = self.run_episode(render=False)
            all_comm_A.extend(info["comm_A"])
            all_comm_B.extend(info["comm_B"])

        if len(all_comm_A) == 0:
            return {
                "mean_comm_A": 0.0,
                "std_comm_A": 0.0,
                "mean_comm_B": 0.0,
                "std_comm_B": 0.0,
                "corr_AB": 0.0,
            }

        comm_A_arr = np.array(all_comm_A, dtype=np.float32)
        comm_B_arr = np.array(all_comm_B, dtype=np.float32)

        if comm_A_arr.size > 1:
            corr = float(np.corrcoef(comm_A_arr, comm_B_arr)[0, 1])
        else:
            corr = 0.0

        stats = {
            "num_samples": int(comm_A_arr.size),
            "mean_comm_A": float(comm_A_arr.mean()),
            "std_comm_A": float(comm_A_arr.std()),
            "mean_comm_B": float(comm_B_arr.mean()),
            "std_comm_B": float(comm_B_arr.std()),
            "corr_AB": corr,
        }
        return stats

    def visualize_trajectory(self, save_path: str = 'results/trajectory.png') -> None:
        """
        Visualize agent trajectories in an episode.

        Args:
            save_path: Path to save visualization
        """
        obs_A, obs_B = self.env.reset()

        traj_A: List[Tuple[int, int]] = []
        traj_B: List[Tuple[int, int]] = []

        # initial positions
        traj_A.append(self.env.agent_positions[0])
        traj_B.append(self.env.agent_positions[1])

        while True:
            action_A, comm_A = self._select_greedy(obs_A, self.model_A)
            action_B, comm_B = self._select_greedy(obs_B, self.model_B)

            (next_obs_A, next_obs_B), reward, done = self.env.step(
                action_A, action_B, comm_A, comm_B
            )

            traj_A.append(self.env.agent_positions[0])
            traj_B.append(self.env.agent_positions[1])

            obs_A, obs_B = next_obs_A, next_obs_B

            if done or len(traj_A) >= self.env.max_steps:
                break

        H, W = self.env.grid_size
        grid = self.env.grid

        plt.figure(figsize=(6, 6))
        plt.imshow(grid, origin='upper', cmap='gray_r')

        Ay = [p[1] for p in traj_A]
        Ax = [p[0] for p in traj_A]
        By = [p[1] for p in traj_B]
        Bx = [p[0] for p in traj_B]

        # A / B paths
        plt.plot(Ay, Ax, marker='o', linestyle='-', label='Agent A')
        plt.plot(By, Bx, marker='s', linestyle='--', label='Agent B')

        # start positions
        plt.scatter(Ay[0], Ax[0], marker='o', s=100, edgecolors='k', label='A start')
        plt.scatter(By[0], Bx[0], marker='s', s=100, edgecolors='k', label='B start')

        plt.title(f'Agent Trajectories ({self.mode})')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()

    def plot_communication_heatmap(self, save_path: str = 'results/comm_heatmap.png') -> None:
        """
        Create heatmap of communication signals across grid positions.

        Args:
            save_path: Path to save figure
        """
        H, W = self.env.grid_size
        heat_A = np.zeros((H, W), dtype=np.float32)
        count_A = np.zeros((H, W), dtype=np.int32)
        heat_B = np.zeros((H, W), dtype=np.float32)
        count_B = np.zeros((H, W), dtype=np.int32)

        # collect (position, comm) over episodes
        num_episodes = 50
        for _ in range(num_episodes):
            obs_A, obs_B = self.env.reset()

            while True:
                action_A, comm_A = self._select_greedy(obs_A, self.model_A)
                action_B, comm_B = self._select_greedy(obs_B, self.model_B)

                (next_obs_A, next_obs_B), reward, done = self.env.step(
                    action_A, action_B, comm_A, comm_B
                )

                posA = self.env.agent_positions[0]
                posB = self.env.agent_positions[1]

                rA, cA = posA
                rB, cB = posB

                heat_A[rA, cA] += comm_A
                count_A[rA, cA] += 1

                heat_B[rB, cB] += comm_B
                count_B[rB, cB] += 1

                obs_A, obs_B = next_obs_A, next_obs_B

                if done:
                    break

        # avoid division by zero
        avg_A = np.zeros_like(heat_A)
        maskA = count_A > 0
        avg_A[maskA] = heat_A[maskA] / count_A[maskA]

        avg_B = np.zeros_like(heat_B)
        maskB = count_B > 0
        avg_B[maskB] = heat_B[maskB] / count_B[maskB]

        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.title(f"Agent A communication ({self.mode})")
        plt.imshow(avg_A, origin='upper')
        plt.colorbar()

        plt.subplot(1, 2, 2)
        plt.title(f"Agent B communication ({self.mode})")
        plt.imshow(avg_B, origin='upper')
        plt.colorbar()

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()


def load_trained_models(checkpoint_dir: str, mode: str = "full",
                        hidden_dim: int = 128) -> Tuple[nn.Module, nn.Module]:
    """
    Load trained agent models from checkpoint.

    Args:
        checkpoint_dir: Directory containing saved models
        mode: one of 'independent', 'comm', 'full'
        hidden_dim: must match training

    Returns:
        model_A: Agent A's trained model
        model_B: Agent B's trained model
    """

    ts_name_A = f"dqn_agentA_{mode}.pt"
    ts_name_B = f"dqn_agentB_{mode}.pt"

    path_A_ts = os.path.join(checkpoint_dir, ts_name_A)
    path_B_ts = os.path.join(checkpoint_dir, ts_name_B)

    if os.path.exists(path_A_ts) and os.path.exists(path_B_ts):
        model_A = torch.jit.load(path_A_ts, map_location="cpu")
        model_B = torch.jit.load(path_B_ts, map_location="cpu")
        return model_A, model_B

    # If no TorchScript, assume regular state dict
    path_A_sd = os.path.join(checkpoint_dir, f"agentA_{mode}.pth")
    path_B_sd = os.path.join(checkpoint_dir, f"agentB_{mode}.pth")

    model_A = AgentDQN(input_dim=11, hidden_dim=hidden_dim, num_actions=5)
    model_B = AgentDQN(input_dim=11, hidden_dim=hidden_dim, num_actions=5)

    if os.path.exists(path_A_sd):
        state_A = torch.load(path_A_sd, map_location="cpu")
        model_A.load_state_dict(state_A)
    else:
        raise FileNotFoundError(f"Cannot find model for Agent A ({mode}) in {checkpoint_dir}")

    if os.path.exists(path_B_sd):
        state_B = torch.load(path_B_sd, map_location="cpu")
        model_B.load_state_dict(state_B)
    else:
        raise FileNotFoundError(f"Cannot find model for Agent B ({mode}) in {checkpoint_dir}")

    return model_A, model_B


def create_evaluation_report(results: Dict, save_path: str = 'results/evaluation_report.json') -> None:
    """
    Create comprehensive evaluation report.

    Args:
        results: Evaluation results
        save_path: Path to save report
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)


def aggregate_training_results(modes, results_dir="results",
                               replay_buffer_size: int = 100000) -> None:
    """
    Aggregate training & eval JSON logs into a single summary JSON.

    - Loads train_stats_{mode}.json (generated in training script)
    - Loads eval_stats_{mode}.json  (generated in training script)
    - Computes final avg50 reward and success
    - Saves to summary_training_eval.json
    """
    summary = {}

    for mode in modes:
        train_path = os.path.join(results_dir, f"train_stats_{mode}.json")
        eval_path = os.path.join(results_dir, f"eval_stats_{mode}.json")

        if not os.path.exists(train_path):
            print(f"[aggregate] Warning: {train_path} not found, skipping mode={mode}")
            continue

        with open(train_path, "r") as f:
            train_stats = json.load(f)

        eval_stats = {}
        if os.path.exists(eval_path):
            with open(eval_path, "r") as f:
                eval_stats = json.load(f)
        else:
            print(f"[aggregate] Warning: {eval_path} not found, eval stats missing for mode={mode}")

        rewards = train_stats.get("rewards", [])
        successes = train_stats.get("successes", [])
        num_episodes = train_stats.get("num_episodes", len(rewards))
        args = train_stats.get("args", {})

        rewards = np.array(rewards, dtype=np.float32) if len(rewards) > 0 else np.array([], dtype=np.float32)
        successes = np.array(successes, dtype=np.float32) if len(successes) > 0 else np.array([], dtype=np.float32)

        window = min(50, len(rewards)) if len(rewards) > 0 else 0
        if window > 0:
            final_avg_reward_50 = float(rewards[-window:].mean())
            final_avg_success_50 = float(successes[-window:].mean())
        else:
            final_avg_reward_50 = 0.0
            final_avg_success_50 = 0.0

        mode_summary = {
            "mode": mode,
            "hyperparams": {
                "learning_rate": args.get("lr", None),
                "batch_size": args.get("batch_size", None),
                "epsilon_start": args.get("epsilon_start", None),
                "epsilon_end": args.get("epsilon_end", None),
                "epsilon_decay": args.get("epsilon_decay", None),
                "warmup": args.get("warmup", None),
                "replay_buffer_size": replay_buffer_size,
                "hidden_dim": args.get("hidden_dim", None),
                "target_update": args.get("target_update", None),
                "max_grad_norm": args.get("max_grad_norm", None),
            },
            "training": {
                "num_episodes": num_episodes,
                "final_avg_reward_50": final_avg_reward_50,
                "final_avg_success_50": final_avg_success_50,
            },
            "evaluation": {
                "eval_episodes": eval_stats.get("eval_episodes", None),
                "mean_reward": eval_stats.get("mean_reward", None),
                "success_rate": eval_stats.get("success_rate", None),
            },
        }

        summary[mode] = mode_summary

    out_path = os.path.join(results_dir, "summary_training_eval.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[aggregate] Saved training/eval summary to {out_path}")


def main():
    """
    Run full evaluation suite on trained models for all modes,
    and aggregate training/eval logs into a summary JSON.
    """
    checkpoint_dir = os.path.join("results", "agent_models")
    os.makedirs("results", exist_ok=True)

    modes = ["independent", "comm", "full"]
    all_results = {}

    # 1) 环境下跑 policy，得到 performance + communication + 轨迹/heatmap
    for mode in modes:
        print(f"\n==== Evaluating mode: {mode} ====")
        model_A, model_B = load_trained_models(checkpoint_dir, mode=mode, hidden_dim=128)

        env = MultiAgentEnv(grid_size=(10, 10), max_steps=50, seed=641)
        evaluator = MultiAgentEvaluator(env, model_A, model_B, mode=mode)

        perf_stats = evaluator.evaluate_performance(num_episodes=100)
        print("Performance:", perf_stats)

        comm_stats = evaluator.analyze_communication(num_episodes=50)
        print("Communication:", comm_stats)

        traj_path = f"results/trajectory_{mode}.png"
        heatmap_path = f"results/comm_heatmap_{mode}.png"
        evaluator.visualize_trajectory(save_path=traj_path)
        evaluator.plot_communication_heatmap(save_path=heatmap_path)

        mode_results = {
            "mode": mode,
            "performance": perf_stats,
            "communication": comm_stats,
            "plots": {
                "trajectory": traj_path,
                "comm_heatmap": heatmap_path,
            },
        }

        report_path = f"results/evaluation_report_{mode}.json"
        create_evaluation_report(mode_results, save_path=report_path)
        all_results[mode] = mode_results

    create_evaluation_report(all_results, save_path="results/evaluation_report_all_modes.json")

    # 2) 再基于训练脚本生成的 JSON 做一次聚合：
    #    - hyperparameters
    #    - final train curves统计
    #    - final eval success rates
    aggregate_training_results(modes, results_dir="results")


if __name__ == '__main__':
    main()
