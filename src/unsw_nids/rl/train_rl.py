"""RL agent training for NIDS decision-making.

This module implements both DQN (Deep Q-Network) and policy gradient methods
for training an agent to make allow/block/flag decisions based on network flow
features and classifier predictions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ..config import RANDOM_SEED, set_seed
from .env import NIDSEnv

try:
    from tqdm import tqdm
except ImportError:
    class SimpleTqdmWrapper:
        def __init__(self, iterable, *args, **kwargs):
            self._iter = iter(iterable)
            self._iterable = iterable

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._iter)

        def set_description(self, *args, **kwargs):
            pass

        def close(self):
            pass

        @property
        def disable(self):
            return True

    def tqdm(iterable, *args, **kwargs):
        return SimpleTqdmWrapper(iterable)


class DQNNetwork(nn.Module):
    """Deep Q-Network for learning action-value function."""

    def __init__(self, input_dim: int, num_actions: int = 3, hidden_dim: int = 128) -> None:
        """Initialize DQN network.
        
        Args:
            input_dim: Observation space dimension
            num_actions: Number of possible actions (3 for ALLOW/BLOCK/FLAG)
            hidden_dim: Size of hidden layers
        """
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning Q-values for all actions."""
        return self.network(x)


class ReplayBuffer:
    """Experience replay buffer for DQN training."""

    def __init__(self, capacity: int = 10000) -> None:
        """Initialize replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
        """
        self.capacity = capacity
        self.memory: list = []
        self.position = 0

    def push(self, experience: tuple) -> None:
        """Store an experience transition."""
        if len(self.memory) < self.capacity:
            self.memory.append(experience)
        else:
            self.memory[self.position % self.capacity] = experience
            self.position += 1

    def sample(self, batch_size: int) -> tuple:
        """Sample a batch of experiences for training."""
        batch = np.random.choice(len(self.memory), batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*[self.memory[i] for i in batch])
        return (
            torch.stack(states),
            torch.tensor(actions),
            torch.tensor(rewards, dtype=torch.float32),
            torch.stack(next_states),
            torch.tensor(dones),
        )

    def __len__(self) -> int:
        return len(self.memory)


class DQNAgent:
    """DQN agent for NIDS action selection."""

    def __init__(
        self,
        env: NIDSEnv,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_capacity: int = 10000,
        batch_size: int = 64,
        device: Optional[torch.device] = None,
    ) -> None:
        """Initialize DQN agent.
        
        Args:
            env: NIDS environment
            learning_rate: Adam optimizer learning rate
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Exploration decay rate
            buffer_capacity: Replay buffer capacity
            batch_size: Training batch size
            device: PyTorch device (cuda or cpu)
        """
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Networks
        self.q_network = DQNNetwork(env.observation_space.shape[0], env.action_space.n).to(
            self.device
        )
        self.target_network = DQNNetwork(env.observation_space.shape[0], env.action_space.n).to(
            self.device
        )
        self.target_network.load_state_dict(self.q_network.state_dict())

        # Optimizer and loss
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()

        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Select an action using epsilon-greedy policy.
        
        Args:
            state: Current observation
            training: Whether in training mode (affects exploration)
            
        Returns:
            Action index (0, 1, or 2)
        """
        if training and np.random.random() < self.epsilon:
            return self.env.action_space.sample()

        with torch.no_grad():
            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax(dim=1).item()

    def train_step(self) -> float:
        """Perform one training step on a batch from replay buffer.
        
        Returns:
            Loss value for monitoring
        """
        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )

        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Compute Q-values
        q_values = self.q_network(states)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute target Q-values
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(dim=1)[0]
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones.float())

        # Compute loss
        loss = self.criterion(q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()

    def update_target_network(self) -> None:
        """Update target network with current Q-network weights."""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def decay_epsilon(self) -> None:
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)


def train_dqn_agent(
    env: NIDSEnv,
    sample_features: np.ndarray,
    sample_preds: np.ndarray,
    sample_confidences: np.ndarray,
    sample_true_labels: np.ndarray,
    episodes: int = 100,
    max_steps_per_episode: int = 1000,
    target_update_freq: int = 10,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> dict:
    """Train a DQN agent in the NIDS environment.
    
    Args:
        env: NIDS environment
        episodes: Number of training episodes
        max_steps_per_episode: Maximum steps per episode
        target_update_freq: Update target network every N episodes
        device: PyTorch device
        verbose: Whether to print training progress
        
    Returns:
        Dictionary containing training metrics
    """
    agent = DQNAgent(env, device=device)
    num_samples = sample_features.shape[0]
    episode_rewards = []
    episode_losses = []

    pbar = tqdm(range(episodes), disable=not verbose)
    for episode in pbar:
        state, _ = env.reset()
        episode_reward = 0.0
        episode_loss = 0.0
        loss_count = 0

        for step in range(max_steps_per_episode):
            # Pick a random sample and inject into environment state
            idx = np.random.randint(0, num_samples)
            env.set_sample(
                features=sample_features[idx],
                prediction=sample_preds[idx],
                confidence=sample_confidences[idx],
                true_label=sample_true_labels[idx],
            )
            state = env.state.copy()

            # Select action
            action = agent.select_action(state, training=True)

            # Execute action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Store experience
            agent.replay_buffer.push(
                (
                    torch.from_numpy(state).float(),
                    action,
                    reward,
                    torch.from_numpy(next_state).float(),
                    done,
                )
            )

            # Train
            loss = agent.train_step()
            if loss > 0:
                episode_loss += loss
                loss_count += 1

            episode_reward += reward
            state = next_state

            if done:
                break

        # Update exploration rate
        agent.decay_epsilon()

        # Update target network
        if (episode + 1) % target_update_freq == 0:
            agent.update_target_network()

        episode_rewards.append(episode_reward)
        if loss_count > 0:
            episode_losses.append(episode_loss / loss_count)

        if verbose:
            avg_reward = np.mean(episode_rewards[-10:])
            pbar.set_description(
                f"Episode {episode + 1} | "
                f"Reward: {episode_reward:.2f} | "
                f"Avg(10): {avg_reward:.2f} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    return {
        "agent": agent,
        "episode_rewards": episode_rewards,
        "episode_losses": episode_losses,
        "final_epsilon": agent.epsilon,
    }


def evaluate_dqn_agent(
    agent: DQNAgent,
    env: NIDSEnv,
    sample_features: np.ndarray,
    sample_preds: np.ndarray,
    sample_confidences: np.ndarray,
    sample_true_labels: np.ndarray,
    episodes: int = 10,
    max_steps_per_episode: int = 1000,
    verbose: bool = True,
) -> dict:
    """Evaluate a trained DQN agent.
    
    Args:
        agent: Trained DQN agent
        env: NIDS environment
        episodes: Number of evaluation episodes
        max_steps_per_episode: Maximum steps per episode
        verbose: Whether to print evaluation progress
        
    Returns:
        Dictionary containing evaluation metrics
    """
    episode_rewards = []
    action_counts = {0: 0, 1: 0, 2: 0}

    num_samples = sample_features.shape[0]
    pbar = tqdm(range(episodes), disable=not verbose)
    for episode in pbar:
        state, _ = env.reset()
        episode_reward = 0.0

        for step in range(max_steps_per_episode):
            idx = np.random.randint(0, num_samples)
            env.set_sample(
                features=sample_features[idx],
                prediction=sample_preds[idx],
                confidence=sample_confidences[idx],
                true_label=sample_true_labels[idx],
            )
            state = env.state.copy()

            action = agent.select_action(state, training=False)
            action_counts[action] += 1

            next_state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            state = next_state

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)

        if verbose:
            avg_reward = np.mean(episode_rewards)
            pbar.set_description(f"Eval Episode {episode + 1} | Reward: {episode_reward:.2f}")

    return {
        "mean_reward": np.mean(episode_rewards),
        "std_reward": np.std(episode_rewards),
        "episode_rewards": episode_rewards,
        "action_distribution": action_counts,
    }


def save_dqn_agent(
    agent: DQNAgent,
    save_path: Path | str = Path("models/dqn_agent.pt"),
) -> None:
    """Save DQN agent to disk.
    
    Args:
        agent: DQN agent to save
        save_path: Path to save checkpoint
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "q_network_state": agent.q_network.state_dict(),
            "target_network_state": agent.target_network.state_dict(),
            "optimizer_state": agent.optimizer.state_dict(),
            "epsilon": agent.epsilon,
        },
        save_path,
    )


def load_dqn_agent(
    env: NIDSEnv,
    load_path: Path | str = Path("models/dqn_agent.pt"),
    device: Optional[torch.device] = None,
) -> DQNAgent:
    """Load a saved DQN agent.
    
    Args:
        env: NIDS environment
        load_path: Path to load checkpoint from
        device: PyTorch device
        
    Returns:
        Loaded DQN agent
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = DQNAgent(env, device=device)

    checkpoint = torch.load(load_path, map_location=device)
    agent.q_network.load_state_dict(checkpoint["q_network_state"])
    agent.target_network.load_state_dict(checkpoint["target_network_state"])
    agent.optimizer.load_state_dict(checkpoint["optimizer_state"])
    agent.epsilon = checkpoint["epsilon"]

    return agent