"""Reinforcement Learning environment for NIDS decision-making.

This environment wraps a trained intrusion detection classifier and allows
an RL agent to learn allow/block/flag decisions based on network flow features
and classifier predictions.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
from gymnasium import Env, spaces


class NIDSEnv(Env):
    """Markov Decision Process for NIDS traffic classification and response.
    
    State Space:
    - Network flow features (continuous)
    - Classifier confidence for top-2 predicted classes
    - Current episode statistics (alerts, blocks, passes)
    
    Action Space:
    - 0: ALLOW (pass traffic)
    - 1: BLOCK (drop traffic)
    - 2: FLAG (log and alert, allow traffic)
    
    Reward Signal:
    - Positive: Correctly handling attacks (blocking malicious, allowing benign)
    - Negative: False positives (blocking benign), false negatives (allowing malicious)
    """

    ACTIONS = ["ALLOW", "BLOCK", "FLAG"]
    ACTION_TO_IDX = {"ALLOW": 0, "BLOCK": 1, "FLAG": 2}
    IDX_TO_ACTION = {0: "ALLOW", 1: "BLOCK", 2: "FLAG"}

    def __init__(
        self,
        feature_dim: int = 195,
        num_classes: int = 10,
        max_steps: int = 1000,
        benign_classes: Optional[list[int]] = None,
        attack_penalty: float = -1.0,
        false_positive_penalty: float = -0.5,
        true_positive_reward: float = 1.0,
        true_negative_reward: float = 0.1,
    ) -> None:
        """Initialize the NIDS RL environment.
        
        Args:
            feature_dim: Dimension of network flow features (default: preprocessed features)
            num_classes: Number of attack classification classes
            max_steps: Maximum steps per episode
            benign_classes: List of class indices considered benign/normal (default: [6] for "Normal")
            attack_penalty: Reward for missed attacks (allowing malicious traffic)
            false_positive_penalty: Reward for blocking benign traffic
            true_positive_reward: Reward for correctly blocking attacks
            true_negative_reward: Reward for correctly allowing benign traffic
        """
        super().__init__()

        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.max_steps = max_steps
        self.benign_classes = benign_classes or [6]  # Class 6 is typically "Normal"

        # Reward shaping parameters
        self.attack_penalty = attack_penalty
        self.false_positive_penalty = false_positive_penalty
        self.true_positive_reward = true_positive_reward
        self.true_negative_reward = true_negative_reward

        # Define action and observation spaces
        # Action: 0=ALLOW, 1=BLOCK, 2=FLAG
        self.action_space = spaces.Discrete(3)

        # Observation: [features (195) + top_2_confidence (2) + episode_stats (3)]
        # episode_stats: [alerts_count, blocks_count, current_step]
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(feature_dim + 5,),
            dtype=np.float32,
        )

        # Episode state
        self.current_step = 0
        self.state: np.ndarray = np.zeros(self.observation_space.shape, dtype=np.float32)
        self.current_features: np.ndarray = np.zeros(feature_dim, dtype=np.float32)
        self.current_prediction: int = 0
        self.current_confidence: np.ndarray = np.zeros(num_classes, dtype=np.float32)
        self.true_label: int = 0

        # Episode statistics
        self.episode_alerts = 0
        self.episode_blocks = 0
        self.episode_allow_benign = 0
        self.episode_allow_malicious = 0

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment for a new episode.
        
        Args:
            seed: Random seed for reproducibility
            
        Returns:
            Tuple of (observation, info)
        """
        super().reset(seed=seed)

        self.current_step = 0
        self.state = np.zeros(self.observation_space.shape, dtype=np.float32)
        self.current_features = np.zeros(self.feature_dim, dtype=np.float32)
        self.current_prediction = 0
        self.current_confidence = np.zeros(self.num_classes, dtype=np.float32)
        self.true_label = 0

        self.episode_alerts = 0
        self.episode_blocks = 0
        self.episode_allow_benign = 0
        self.episode_allow_malicious = 0

        return self.state, {}

    def set_sample(
        self,
        features: np.ndarray,
        prediction: int,
        confidence: np.ndarray,
        true_label: int,
    ) -> None:
        """Set the current sample for the environment.
        
        This allows the environment to be stepped through a real dataset
        with actual classifier predictions.
        
        Args:
            features: Network flow features (shape: feature_dim)
            prediction: Predicted class index from classifier
            confidence: Confidence/probability for each class (shape: num_classes)
            true_label: Ground truth class label
        """
        self.current_features = features.astype(np.float32)
        self.current_prediction = prediction
        self.current_confidence = confidence.astype(np.float32)
        self.true_label = true_label

        # Build observation: [normalized_features, top_2_confidence, episode_stats]
        self.state[:self.feature_dim] = np.clip(self.current_features, 0, 1)

        # Top 2 confidence scores
        top2_conf = np.argsort(self.current_confidence)[-2:][::-1]
        self.state[self.feature_dim : self.feature_dim + 2] = self.current_confidence[top2_conf]

        # Episode statistics (normalized)
        self.state[self.feature_dim + 2] = self.episode_alerts / max(1, self.max_steps)
        self.state[self.feature_dim + 3] = self.episode_blocks / max(1, self.max_steps)
        self.state[self.feature_dim + 4] = self.current_step / self.max_steps

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict[str, Any]]:
        """Execute one step of the environment.
        
        Args:
            action: Action index (0=ALLOW, 1=BLOCK, 2=FLAG)
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        assert self.action_space.contains(action), f"Invalid action: {action}"

        self.current_step += 1
        done = self.current_step >= self.max_steps
        reward = self._compute_reward(action)

        # Update episode statistics
        if action == 1:  # BLOCK
            self.episode_blocks += 1
        elif action == 2:  # FLAG
            self.episode_alerts += 1

        if action == 0:  # ALLOW
            is_benign = self.true_label in self.benign_classes
            if is_benign:
                self.episode_allow_benign += 1
            else:
                self.episode_allow_malicious += 1

        # Update observation
        self.state[self.feature_dim + 2] = self.episode_alerts / max(1, self.max_steps)
        self.state[self.feature_dim + 3] = self.episode_blocks / max(1, self.max_steps)
        self.state[self.feature_dim + 4] = self.current_step / self.max_steps

        info = {
            "action": self.IDX_TO_ACTION[action],
            "prediction": self.current_prediction,
            "true_label": self.true_label,
            "confidence": float(self.current_confidence[self.current_prediction]),
            "is_benign": self.true_label in self.benign_classes,
        }

        return self.state.copy(), reward, done, False, info

    def _compute_reward(self, action: int) -> float:
        """Compute reward for the given action.
        
        Reward logic:
        - Correctly blocking attacks: +true_positive_reward
        - Correctly allowing benign: +true_negative_reward
        - Blocking benign (false positive): false_positive_penalty
        - Allowing attacks (false negative): attack_penalty
        
        Args:
            action: Action index (0=ALLOW, 1=BLOCK, 2=FLAG)
            
        Returns:
            Scalar reward value
        """
        is_benign = self.true_label in self.benign_classes
        is_attack = not is_benign

        if action == 0:  # ALLOW
            if is_benign:
                return self.true_negative_reward
            else:
                return self.attack_penalty  # Allowed malicious traffic
        elif action == 1:  # BLOCK
            if is_attack:
                return self.true_positive_reward  # Correctly blocked attack
            else:
                return self.false_positive_penalty  # Blocked benign traffic
        elif action == 2:  # FLAG
            # FLAG is neutral - log without blocking
            # Cost of alerting but allows analysis
            if is_attack:
                return self.true_positive_reward * 0.5  # Alert but allows through
            else:
                return 0.0  # Benign traffic flagged (inefficient but not harmful)

        return 0.0

    def render(self, mode: str = "human") -> Optional[str]:
        """Render the current state (for debugging)."""
        if mode == "human":
            status = (
                f"Step {self.current_step}/{self.max_steps} | "
                f"Pred: {self.current_prediction} | "
                f"True: {self.true_label} | "
                f"Confidence: {self.current_confidence[self.current_prediction]:.3f}"
            )
            return status
        return None
