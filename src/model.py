"""
Deep Q-Network (DQN) PyTorch model for Tetris AI Agent.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from .config import NUM_ACTIONS, LEARNING_RATE


class DQN(nn.Module):
    """Simple Deep Q-Network for Tetris - with better feature engineering."""
    
    def __init__(self, state_dim: int):
        """
        Initialize DQN with 2-layer architecture for state features.
        
        Args:
            state_dim: Input state dimension (50: heights, holes, bumpiness, aggregates, piece info, danger)
        """
        super(DQN, self).__init__()
        
        # 2-layer network optimized for feature learning
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, NUM_ACTIONS)
        
        self.relu = nn.ReLU()
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through network.
        
        Args:
            state: Input state tensor (batch_size, state_dim)
        
        Returns:
            Q-values for each action (batch_size, NUM_ACTIONS)
        """
        x = self.relu(self.fc1(state))
        x = self.relu(self.fc2(x))
        q_values = self.fc3(x)
        
        return q_values


class DQNAgent:
    """DQN Agent for playing Tetris."""
    
    def __init__(self, state_dim: int, device: str = "cpu"):
        """
        Initialize DQN Agent.
        
        Args:
            state_dim: Dimensionality of input state
            device: "cpu" or "cuda"
        """
        self.device = device
        self.state_dim = state_dim
        
        # Main and target networks
        self.q_network = DQN(state_dim).to(device)
        self.target_network = DQN(state_dim).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=LEARNING_RATE)
        self.loss_fn = nn.MSELoss()
        
        # Training step counter
        self.train_steps = 0
    
    def select_action(self, state: torch.Tensor, epsilon: float) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state tensor (1, state_dim)
            epsilon: Exploration probability
        
        Returns:
            Action index (0-3)
        """
        if torch.rand(1).item() < epsilon:
            return torch.randint(0, NUM_ACTIONS, (1,)).item()
        else:
            with torch.no_grad():
                q_values = self.q_network(state)
                return q_values.argmax(dim=1).item()
    
    def update(self, batch: dict, gamma: float) -> float:
        """
        Update Q-network using Double DQN to reduce overestimation.
        Double DQN: Use online network to select action, target network to evaluate.
        
        Args:
            batch: Dictionary with keys 'state', 'action', 'reward', 'next_state', 'done'
            gamma: Discount factor
        
        Returns:
            Loss value
        """
        states = batch['state'].to(self.device)
        actions = batch['action'].to(self.device)
        rewards = batch['reward'].to(self.device)
        next_states = batch['next_state'].to(self.device)
        dones = batch['done'].to(self.device)
        
        # Compute Q(s, a) using online network
        q_values = self.q_network(states)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Double DQN: Select action using online network, evaluate with target network
        with torch.no_grad():
            # Select best action using online network
            next_actions = self.q_network(next_states).argmax(dim=1)
            # Evaluate with target network
            next_q_values = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q_values = rewards + gamma * next_q_values * (1 - dones)
        
        # Compute loss
        loss = self.loss_fn(q_values, target_q_values)
        
        # Update with strong gradient clipping
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        self.train_steps += 1
        
        return loss.item()
    
    def update_target_network(self):
        """Update target network weights to match Q-network."""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def save(self, path: str):
        """Save model to disk."""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'train_steps': self.train_steps,
        }, path)
    
    def load(self, path: str):
        """Load model from disk."""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.train_steps = checkpoint['train_steps']
