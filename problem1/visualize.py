"""
Visualization utilities for gridworld and policies.
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from typing import Optional, Tuple
import os


class GridWorldVisualizer:
    """
    Visualizer for gridworld environment, value functions, and policies.
    """

    def __init__(self, grid_size: int = 5):
        """
        Initialize visualizer.

        Args:
            grid_size: Size of grid
        """
        self.grid_size = grid_size

        # Define special positions
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.obstacles = [(1, 2), (2, 1)]
        self.penalties = [(3, 3), (3, 0)]
        self.vis_dir = os.path.join("results", "visualizations")
        os.makedirs(self.vis_dir, exist_ok=True)

    def plot_value_function(self, values: np.ndarray, title: str = "Value Function") -> None:
        """
        Plot value function as heatmap.

        Args:
            values: Value function V(s) for each state
            title: Plot title
        """
        # TODO: Reshape values to 2D grid
        # TODO: Create heatmap with appropriate colormap
        # TODO: Mark special cells (start, goal, obstacles, penalties)
        # TODO: Add colorbar and labels
        # TODO: Save figure to results/visualizations/
        grid = values.reshape(self.grid_size, self.grid_size)

        plt.figure(figsize=(5, 5))
        im = plt.imshow(grid, origin='upper')
        plt.title(title)
        plt.colorbar(im, label='V(s)')

        # Mark special cells
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                pos = (r, c)
                text = None
                if pos == self.start_pos:
                    text = 'S'
                elif pos == self.goal_pos:
                    text = 'G'
                elif pos in self.obstacles:
                    text = 'X'
                elif pos in self.penalties:
                    text = 'P'

                if text is not None:
                    plt.text(c, r, text,
                             ha='center', va='center',
                             fontsize=10, fontweight='bold',
                             color='white')

        plt.xticks(range(self.grid_size))
        plt.yticks(range(self.grid_size))
        plt.grid(color='black', linewidth=0.5, linestyle='-', alpha=0.3)

        out_path = os.path.join(self.vis_dir, "value_function.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()

    def plot_policy(self, policy: np.ndarray, title: str = "Optimal Policy") -> None:
        """
        Plot policy with arrows showing optimal actions.

        Args:
            policy: Array of optimal actions for each state
            title: Plot title
        """
        # TODO: Create grid plot
        # TODO: For each state:
        #       - Draw arrow indicating action direction
        #       - Handle special cells appropriately
        # TODO: Mark start, goal, obstacles, penalties
        # TODO: Save figure to results/visualizations/

        policy_grid = policy.reshape(self.grid_size, self.grid_size)

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.set_xlim(-0.5, self.grid_size - 0.5)
        ax.set_ylim(self.grid_size - 0.5, -0.5)  # y 轴反转以匹配网格视觉
        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))
        ax.grid(color='black', linewidth=0.5, linestyle='-', alpha=0.3)
        ax.set_title(title)

        for r in range(self.grid_size):
            for c in range(self.grid_size):
                pos = (r, c)
                if pos in self.obstacles:
                    color = 'black'
                elif pos in self.penalties:
                    color = 'red'
                elif pos == self.goal_pos:
                    color = 'green'
                elif pos == self.start_pos:
                    color = 'blue'
                else:
                    color = 'lightgray'
                rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                     facecolor=color, alpha=0.3)
                ax.add_patch(rect)

        # actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
        arrow_deltas = {
            0: (0, -0.3),   # up
            1: (0.3, 0),    # right
            2: (0, 0.3),    # down
            3: (-0.3, 0),   # left
        }

        for r in range(self.grid_size):
            for c in range(self.grid_size):
                pos = (r, c)

                # special cells 不画箭头
                if pos in self.obstacles or pos == self.goal_pos:
                    continue

                a = policy_grid[r, c]
                dx, dy = arrow_deltas.get(int(a), (0, 0))

                ax.arrow(c, r, dx, dy,
                         head_width=0.15, head_length=0.15,
                         length_includes_head=True)

        # 标记 start / goal 字母
        ax.text(self.start_pos[1], self.start_pos[0], 'S',
                ha='center', va='center', fontsize=12, fontweight='bold', color='blue')
        ax.text(self.goal_pos[1], self.goal_pos[0], 'G',
                ha='center', va='center', fontsize=12, fontweight='bold', color='green')

        out_path = os.path.join(self.vis_dir, "policy.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()

    def plot_q_function(self, q_values: np.ndarray, title: str = "Q-Function") -> None:
        """
        Plot Q-function with multiple subplots for each action.

        Args:
            q_values: Q-function Q(s,a)
            title: Plot title
        """
        # TODO: Create subplot for each action
        # TODO: For each action:
        #       - Show Q-values as heatmap
        #       - Mark special cells
        # TODO: Add overall title and save

        n_states, n_actions = q_values.shape
        assert n_states == self.grid_size ** 2, "q_values state dim mismatch"

        action_names = ['UP', 'RIGHT', 'DOWN', 'LEFT']
        fig, axes = plt.subplots(2, 2, figsize=(8, 7))
        axes = axes.flatten()

        for a in range(n_actions):
            ax = axes[a]
            grid = q_values[:, a].reshape(self.grid_size, self.grid_size)
            im = ax.imshow(grid, origin='upper')
            ax.set_title(f"Action {a}: {action_names[a]}")
            ax.set_xticks(range(self.grid_size))
            ax.set_yticks(range(self.grid_size))

            # 标 special cells
            for r in range(self.grid_size):
                for c in range(self.grid_size):
                    pos = (r, c)
                    text = None
                    if pos == self.start_pos:
                        text = 'S'
                    elif pos == self.goal_pos:
                        text = 'G'
                    elif pos in self.obstacles:
                        text = 'X'
                    elif pos in self.penalties:
                        text = 'P'
                    if text is not None:
                        ax.text(c, r, text,
                                ha='center', va='center',
                                fontsize=9, fontweight='bold',
                                color='white')

            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.suptitle(title)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        out_path = os.path.join(self.vis_dir, "q_function.png")
        plt.savefig(out_path, dpi=200)
        plt.close()

    def plot_convergence(self, vi_history: list, qi_history: list) -> None:
        """
        Plot convergence curves for both algorithms.

        Args:
            vi_history: Value iteration convergence history
            qi_history: Q-iteration convergence history
        """
        # TODO: Plot Bellman error vs iteration for both algorithms
        # TODO: Use log scale for y-axis
        # TODO: Add legend and labels
        # TODO: Save figure

        plt.figure(figsize=(6, 4))
        if len(vi_history) > 0:
            plt.plot(range(1, len(vi_history) + 1), vi_history, label='Value Iteration')
        if len(qi_history) > 0:
            plt.plot(range(1, len(qi_history) + 1), qi_history, label='Q-Iteration')

        plt.yscale('log')
        plt.xlabel("Iteration")
        plt.ylabel("Bellman Error (log scale)")
        plt.title("Convergence of Value Iteration and Q-Iteration")
        plt.legend()
        plt.grid(True, alpha=0.3)

        out_path = os.path.join(self.vis_dir, "convergence.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()

    def create_comparison_figure(self, vi_values: np.ndarray, qi_values: np.ndarray,
                                vi_policy: np.ndarray, qi_policy: np.ndarray) -> None:
        """
        Create comparison figure showing both algorithms' results.

        Args:
            vi_values: Value function from Value Iteration
            qi_values: Value function from Q-Iteration
            vi_policy: Policy from Value Iteration
            qi_policy: Policy from Q-Iteration
        """
        # TODO: Create 2x2 subplot
        #       - Top left: VI value function
        #       - Top right: QI value function
        #       - Bottom left: VI policy
        #       - Bottom right: QI policy
        # TODO: Highlight any differences
        # TODO: Save comprehensive comparison figure

        vi_grid = vi_values.reshape(self.grid_size, self.grid_size)
        qi_grid = qi_values.reshape(self.grid_size, self.grid_size)
        vi_pi_grid = vi_policy.reshape(self.grid_size, self.grid_size)
        qi_pi_grid = qi_policy.reshape(self.grid_size, self.grid_size)

        fig, axes = plt.subplots(2, 2, figsize=(10, 9))

        # Top-left: VI values
        ax = axes[0, 0]
        im1 = ax.imshow(vi_grid, origin='upper')
        ax.set_title("Value Iteration: V(s)")
        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))
        fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)

        # Top-right: QI values
        ax = axes[0, 1]
        im2 = ax.imshow(qi_grid, origin='upper')
        ax.set_title("Q-Iteration: V(s) = max_a Q(s,a)")
        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))
        fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

        # Bottom-left: VI policy
        self._plot_policy_on_axis(axes[1, 0], vi_pi_grid, "Value Iteration: Policy")

        # Bottom-right: QI policy
        self._plot_policy_on_axis(axes[1, 1], qi_pi_grid, "Q-Iteration: Policy")

        fig.suptitle("Comparison of Value Iteration and Q-Iteration", fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        out_path = os.path.join(self.vis_dir, "comparison.png")
        plt.savefig(out_path, dpi=200)
        plt.close()

    def _plot_policy_on_axis(self, ax, policy_grid: np.ndarray, title: str):
        ax.set_xlim(-0.5, self.grid_size - 0.5)
        ax.set_ylim(self.grid_size - 0.5, -0.5)
        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))
        ax.grid(color='black', linewidth=0.5, linestyle='-', alpha=0.3)
        ax.set_title(title)

        for r in range(self.grid_size):
            for c in range(self.grid_size):
                pos = (r, c)
                if pos in self.obstacles:
                    color = 'black'
                elif pos in self.penalties:
                    color = 'red'
                elif pos == self.goal_pos:
                    color = 'green'
                elif pos == self.start_pos:
                    color = 'blue'
                else:
                    color = 'lightgray'
                rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                     facecolor=color, alpha=0.3)
                ax.add_patch(rect)

        arrow_deltas = {
            0: (0, -0.3),  # up
            1: (0.3, 0),  # right
            2: (0, 0.3),  # down
            3: (-0.3, 0),  # left
        }

        for r in range(self.grid_size):
            for c in range(self.grid_size):
                pos = (r, c)
                if pos in self.obstacles or pos == self.goal_pos:
                    continue
                a = int(policy_grid[r, c])
                dx, dy = arrow_deltas.get(a, (0, 0))
                ax.arrow(c, r, dx, dy,
                         head_width=0.15, head_length=0.15,
                         length_includes_head=True)

        ax.text(self.start_pos[1], self.start_pos[0], 'S',
                ha='center', va='center', fontsize=12, fontweight='bold', color='blue')
        ax.text(self.goal_pos[1], self.goal_pos[0], 'G',
                ha='center', va='center', fontsize=12, fontweight='bold', color='green')

def visualize_results():
    """
    Load and visualize saved results from training.
    """
    # TODO: Load saved value functions and policies
    # TODO: Create visualizer instance
    # TODO: Generate all visualization plots
    # TODO: Print summary statistics

    vis_dir = os.path.join("results", "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    vi_values_path = "results/value_iteration_values.npy"
    vi_policy_path = "results/value_iteration_policy.npy"
    qi_values_path = "results/q_iteration_values.npy"
    qi_policy_path = "results/q_iteration_policy.npy"
    qi_qvalues_path = "results/q_iteration_qvalues.npy"

    if not (os.path.exists(vi_values_path) and os.path.exists(vi_policy_path) and
            os.path.exists(qi_values_path) and os.path.exists(qi_policy_path)):
        print("Some result files are missing. Please run the training script first.")
        return

    vi_values = np.load(vi_values_path)
    vi_policy = np.load(vi_policy_path)
    qi_values = np.load(qi_values_path)
    qi_policy = np.load(qi_policy_path)

    if os.path.exists(qi_qvalues_path):
        qi_qvalues = np.load(qi_qvalues_path)
    else:
        qi_qvalues = None

    grid_size = int(np.sqrt(len(vi_values)))
    visualizer = GridWorldVisualizer(grid_size=grid_size)

    visualizer.plot_value_function(vi_values, title="Value Iteration: Value Function",
                                   )
    visualizer.plot_value_function(qi_values, title="Q-Iteration: Value Function",
                                   )

    visualizer.plot_policy(vi_policy, title="Value Iteration: Optimal Policy",
                           )
    visualizer.plot_policy(qi_policy, title="Q-Iteration: Optimal Policy",
                           )

    if qi_qvalues is not None:
        visualizer.plot_q_function(qi_qvalues,
                                   title="Q-Iteration: Q(s,a)",
                                   )

    visualizer.create_comparison_figure(vi_values, qi_values,
                                        vi_policy, qi_policy,
                                        )

    policies_match = bool(np.array_equal(vi_policy, qi_policy))
    value_max_diff = float(np.max(np.abs(vi_values - qi_values)))

    print("Visualization saved to:", vis_dir)
    print(f"Policies match: {policies_match}")
    print(f"Max |V_vi - V_qi|: {value_max_diff:.6f}")

if __name__ == '__main__':
    visualize_results()