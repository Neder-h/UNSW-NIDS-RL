"""CLI script for training RL agent in NIDS environment."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from unsw_nids.config import get_data_config, set_seed
from unsw_nids.data_utils import load_unsw_nb15_dataframe, train_val_test_split
from unsw_nids.nn_models import build_multiclass_model
from unsw_nids.preprocess import ensure_dense
from unsw_nids.rl.env import NIDSEnv
from unsw_nids.rl.train_rl import evaluate_dqn_agent, save_dqn_agent, train_dqn_agent

import joblib


def main() -> None:
    """Train RL agent for NIDS decision-making."""
    parser = argparse.ArgumentParser(description="Train RL agent for NIDS allow/block/flag decisions.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional path to UNSW_NB15_full.csv (defaults from config if omitted).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models"),
        help="Directory containing trained classifier artifacts.",
    )
    parser.add_argument(
        "--rl-model-dir",
        type=Path,
        default=Path("models"),
        help="Directory to save trained RL agent.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Number of training episodes.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="DQN training batch size.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Learning rate for DQN optimizer.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes after training.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset
    print("\n1. Loading data...")
    config = get_data_config()
    if args.dataset is not None:
        from unsw_nids.config import DataConfig
        config = DataConfig(data_dir=args.dataset.parent, dataset_name=args.dataset.name)

    df = load_unsw_nb15_dataframe(config=config)
    x_train, x_val, x_test, y_train, y_val, y_test = train_val_test_split(
        df, target_col=config.target_column_name
    )

    # Load trained neural network for classifier
    print("\n2. Loading trained classifier...")
    model_dir = Path(args.model_dir)
    preprocessor = joblib.load(model_dir / "preprocessor.joblib")
    label_encoder = joblib.load(model_dir / "label_encoder.joblib")

    x_test_arr = ensure_dense(preprocessor.transform(x_test))
    y_test_arr = y_test.to_numpy()

    nn_model = build_multiclass_model(
        input_dim=x_test_arr.shape[1],
        num_classes=len(label_encoder.classes_),
    )
    state_dict = torch.load(model_dir / "best_nn.pt", map_location=device)
    nn_model.load_state_dict(state_dict)
    nn_model.to(device)
    nn_model.eval()

    print(f"Test set size: {x_test_arr.shape[0]} samples")
    print(f"Feature dimension: {x_test_arr.shape[1]}")
    print(f"Number of classes: {len(label_encoder.classes_)}")

    # Create RL environment
    print("\n3. Initializing RL environment...")
    env = NIDSEnv(
        feature_dim=x_test_arr.shape[1],
        num_classes=len(label_encoder.classes_),
        max_steps=min(1000, len(x_test_arr)),
        benign_classes=[np.where(label_encoder.classes_ == "Normal")[0][0]],
    )
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")

    # Generate classifier predictions on test set
    print("\n4. Generating classifier predictions...")
    with torch.no_grad():
        features_tensor = torch.from_numpy(x_test_arr).float().to(device)
        logits = nn_model(features_tensor)
        confidences = torch.softmax(logits, dim=1).cpu().numpy()
        predictions = logits.argmax(dim=1).cpu().numpy()

    # Encode true labels
    true_label_encoded = label_encoder.transform(y_test_arr)

    print(f"Generated {len(predictions)} predictions")

    # Train RL agent
    print(f"\n5. Training RL agent for {args.episodes} episodes...")

    train_result = train_dqn_agent(
        env,
        sample_features=x_test_arr,
        sample_preds=predictions,
        sample_confidences=confidences,
        sample_true_labels=true_label_encoded,
        episodes=args.episodes,
        max_steps_per_episode=len(x_test_arr),
        target_update_freq=max(1, args.episodes // 10),
        device=device,
        verbose=True,
    )

    agent = train_result["agent"]
    print(f"\nTraining complete!")
    print(f"Mean episode reward: {np.mean(train_result['episode_rewards'][-10:]):.3f}")

    # Evaluate agent
    print(f"\n6. Evaluating agent ({args.eval_episodes} episodes)...")
    eval_result = evaluate_dqn_agent(
        agent,
        env,
        sample_features=x_test_arr,
        sample_preds=predictions,
        sample_confidences=confidences,
        sample_true_labels=true_label_encoded,
        episodes=args.eval_episodes,
        verbose=True,
    )

    print(f"\nEvaluation Results:")
    print(f"  Mean reward: {eval_result['mean_reward']:.3f}")
    print(f"  Std reward: {eval_result['std_reward']:.3f}")
    print(f"  Action distribution: {eval_result['action_distribution']}")

    # Save agent
    print(f"\n7. Saving RL agent...")
    rl_model_dir = Path(args.rl_model_dir)
    rl_model_dir.mkdir(parents=True, exist_ok=True)
    save_dqn_agent(agent, rl_model_dir / "dqn_agent.pt")
    print(f"Saved DQN agent to {rl_model_dir / 'dqn_agent.pt'}")

    print("\n✓ RL training pipeline complete!")


if __name__ == "__main__":
    main()
