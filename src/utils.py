"""
Utility functions for training visualization and monitoring.
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from typing import List, Dict
import torch


class ReplayBuffer:
    """Experience replay buffer with n-step returns."""
    
    def __init__(self, max_size: int = 100000, n_step: int = 3):
        """
        Initialize replay buffer with n-step returns.
        
        Args:
            max_size: Maximum number of transitions to store
            n_step: Number of steps for n-step returns
        """
        self.max_size = max_size
        self.n_step = n_step
        self.buffer = deque(maxlen=max_size)
        self.n_step_buffer = deque(maxlen=n_step)
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool):
        """Store transition and compute n-step return when ready."""
        # Store in n-step buffer
        self.n_step_buffer.append({
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done,
        })
        
        # When we have n steps or episode ends, compute n-step return
        if len(self.n_step_buffer) == self.n_step or done:
            # Compute n-step discounted return
            n_step_return = 0.0
            discount = 1.0
            for transition in self.n_step_buffer:
                n_step_return += transition['reward'] * discount
                discount *= 0.99  # GAMMA
                if transition['done']:
                    break
            
            # Get first state and last next_state for n-step transition
            first_transition = self.n_step_buffer[0]
            last_transition = self.n_step_buffer[-1]
            
            # Store n-step transition
            self.buffer.append({
                'state': first_transition['state'],
                'action': first_transition['action'],
                'reward': n_step_return,
                'next_state': last_transition['next_state'],
                'done': last_transition['done'],
            })
    
    def sample(self, batch_size: int) -> dict:
        """
        Sample a batch of transitions from the buffer.
        
        Args:
            batch_size: Number of transitions to sample
        
        Returns:
            Dictionary with batched tensors
        """
        indices = np.random.randint(0, len(self.buffer), batch_size)
        batch = [self.buffer[i] for i in indices]
        
        states = torch.FloatTensor(np.array([t['state'] for t in batch]))
        actions = torch.LongTensor(np.array([t['action'] for t in batch]))
        rewards = torch.FloatTensor(np.array([t['reward'] for t in batch]))
        next_states = torch.FloatTensor(np.array([t['next_state'] for t in batch]))
        dones = torch.FloatTensor(np.array([float(t['done']) for t in batch]))
        
        return {
            'state': states,
            'action': actions,
            'reward': rewards,
            'next_state': next_states,
            'done': dones,
        }
    
    def __len__(self) -> int:
        return len(self.buffer)


class TrainingMonitor:
    """Monitor and plot training progress."""
    
    def __init__(self, window_size: int = 100):
        """
        Initialize training monitor.
        
        Args:
            window_size: Window size for moving averages
        """
        self.window_size = window_size
        self.episode_rewards = []
        self.episode_lines = []
        self.episode_lengths = []
        self.train_losses = []
        self.q_values = []
        self.moving_avg_rewards = deque(maxlen=window_size)
        self.moving_avg_lines = deque(maxlen=window_size)
    
    def record_episode(self, reward: float, lines: int, length: int):
        """Record metrics for a completed episode."""
        self.episode_rewards.append(reward)
        self.episode_lines.append(lines)
        self.episode_lengths.append(length)
        self.moving_avg_rewards.append(reward)
        self.moving_avg_lines.append(lines)
    
    def record_loss(self, loss: float):
        """Record training loss."""
        self.train_losses.append(loss)
    
    def record_q_values(self, q_value: float):
        """Record Q-value estimate."""
        self.q_values.append(q_value)
    
    def get_stats(self) -> Dict[str, float]:
        """Get current statistics."""
        if len(self.moving_avg_rewards) == 0:
            return {}
        
        return {
            'avg_reward': np.mean(list(self.moving_avg_rewards)),
            'avg_lines': np.mean(list(self.moving_avg_lines)),
            'last_reward': self.episode_rewards[-1] if self.episode_rewards else 0,
            'last_lines': self.episode_lines[-1] if self.episode_lines else 0,
            'avg_loss': np.mean(self.train_losses[-100:]) if self.train_losses else 0,
            'reward_per_line': (np.mean(list(self.moving_avg_rewards)) / max(0.01, np.mean(list(self.moving_avg_lines)))),
        }
    
    def plot(self, save_path: str = None):
        """Plot training progress with 6 subplots."""
        fig, axes = plt.subplots(3, 2, figsize=(16, 14))
        fig.suptitle('Tetris AI Training Progress with N-Step Returns', fontsize=16)
        
        # Flatten axes for easier indexing
        axes = axes.flatten()
        
        # Rewards
        ax = axes[0]
        ax.plot(self.episode_rewards, alpha=0.3, label='Episode Reward')
        if len(self.episode_rewards) >= self.window_size:
            moving_avg = np.convolve(self.episode_rewards, 
                                     np.ones(self.window_size) / self.window_size, 
                                     mode='valid')
            ax.plot(range(self.window_size - 1, len(self.episode_rewards)), 
                   moving_avg, label=f'Moving Avg ({self.window_size})', linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Total Reward')
        ax.set_title('Episode Rewards')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Lines cleared
        ax = axes[1]
        ax.plot(self.episode_lines, alpha=0.3, label='Lines Cleared')
        if len(self.episode_lines) >= self.window_size:
            moving_avg = np.convolve(self.episode_lines, 
                                     np.ones(self.window_size) / self.window_size, 
                                     mode='valid')
            ax.plot(range(self.window_size - 1, len(self.episode_lines)), 
                   moving_avg, label=f'Moving Avg ({self.window_size})', linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Lines Cleared')
        ax.set_title('Lines Cleared per Episode')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Episode lengths
        ax = axes[2]
        ax.plot(self.episode_lengths, alpha=0.5, color='purple')
        if len(self.episode_lengths) >= self.window_size:
            moving_avg = np.convolve(self.episode_lengths, 
                                     np.ones(self.window_size) / self.window_size, 
                                     mode='valid')
            ax.plot(range(self.window_size - 1, len(self.episode_lengths)), 
                   moving_avg, label=f'Moving Avg ({self.window_size})', linewidth=2, color='darkviolet')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Steps')
        ax.set_title('Episode Length (Steps)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Training loss
        ax = axes[3]
        if self.train_losses:
            ax.plot(self.train_losses, alpha=0.5, color='red')
            if len(self.train_losses) >= self.window_size:
                moving_avg = np.convolve(self.train_losses, 
                                         np.ones(self.window_size) / self.window_size, 
                                         mode='valid')
                ax.plot(range(self.window_size - 1, len(self.train_losses)), 
                       moving_avg, label=f'Moving Avg ({self.window_size})', linewidth=2, color='darkred')
            ax.set_xlabel('Training Step')
            ax.set_ylabel('Loss (MSE)')
            ax.set_title('Training Loss')
            ax.set_yscale('log')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Q-values
        ax = axes[4]
        if self.q_values:
            ax.plot(self.q_values, alpha=0.5, color='green')
            if len(self.q_values) >= self.window_size:
                moving_avg = np.convolve(self.q_values, 
                                         np.ones(self.window_size) / self.window_size, 
                                         mode='valid')
                ax.plot(range(self.window_size - 1, len(self.q_values)), 
                       moving_avg, label=f'Moving Avg ({self.window_size})', linewidth=2, color='darkgreen')
            ax.set_xlabel('Training Step')
            ax.set_ylabel('Q-Value Estimate')
            ax.set_title('Q-Values Over Time (N-Step Returns)')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Reward per Line (N-Step Learning Effectiveness)
        ax = axes[5]
        if len(self.episode_lines) > 0 and len(self.episode_rewards) > 0:
            # Calculate reward per line for each episode
            reward_per_line = []
            for r, l in zip(self.episode_rewards, self.episode_lines):
                if l > 0:
                    reward_per_line.append(r / l)
                else:
                    reward_per_line.append(0)
            
            ax.plot(reward_per_line, alpha=0.3, label='Reward/Line', color='orange')
            if len(reward_per_line) >= self.window_size:
                moving_avg = np.convolve(reward_per_line, 
                                         np.ones(self.window_size) / self.window_size, 
                                         mode='valid')
                ax.plot(range(self.window_size - 1, len(reward_per_line)), 
                       moving_avg, label=f'Moving Avg ({self.window_size})', linewidth=2, color='darkorange')
            ax.set_xlabel('Episode')
            ax.set_ylabel('Reward per Line Cleared')
            ax.set_title('N-Step Learning Effectiveness')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
        else:
            plt.show()
        
        plt.close()
    
    def print_stats(self, episode: int):
        """Print current training statistics."""
        stats = self.get_stats()
        if not stats:
            return
        
        print(f"Episode {episode} | "
              f"Avg Reward: {stats['avg_reward']:7.2f} | "
              f"Avg Lines: {stats['avg_lines']:5.2f} | "
              f"Reward/Line: {stats['reward_per_line']:6.2f} | "
              f"Last Lines: {stats['last_lines']:2.0f} | "
              f"Avg Loss: {stats['avg_loss']:8.4f}")
