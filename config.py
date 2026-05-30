import argparse
import os
from dataclasses import dataclass
from typing import List, Optional, Dict


@dataclass(frozen=True)
class DatasetConfig:
    user_num: int
    window_size: int

    batch_size: int
    max_epochs: int
    print_steps: int
    learning_rate: float
    n_warmup_steps: int
    early_stopping_patience: int
    num_workers: int

    dropout: float
    dim: int
    n_heads: int
    gnn_layers: int

    num_anchors: int
    num_noise_trials: int

    tau_initial: float
    tau_min: float
    tau_anneal_rate: float
    ortho_loss_weight: float
    balance_loss_weight: float
    smoothing_loss_weight: float

    future_weight: float
    min_future_weight: float
    future_temperature: float

    p_max: float
    p_warm_ratio: float

    adam_beta1: float
    adam_beta2: float
    adam_eps: float
    weight_decay: float
    lr_num_cycles: float
    lr_min: float

    sample_hop: int


FIXED_MAX_LEN = 200
FIXED_METRIC_K = [10, 50, 100]

COMMON_CONFIG = dict(
    max_epochs=50,
    print_steps=20,
    early_stopping_patience=10,
    num_workers=0,
    adam_beta1=0.9,
    adam_beta2=0.99,
    adam_eps=1e-8,
    weight_decay=1e-2,
    lr_num_cycles=1.0,
    lr_min=1e-4,
    sample_hop=2,
)


DATASET_CONFIGS: Dict[str, DatasetConfig] = {
    "twitter": DatasetConfig(
        user_num=12627 + 2, 
        window_size=3,
        batch_size=32,
        dropout=0.2,
        dim=128,
        gnn_layers=2,  
        n_heads=4,
        num_anchors=16,
        num_noise_trials=32,
        tau_initial=1.0,
        tau_min=0.1,
        tau_anneal_rate=0.02,
        ortho_loss_weight=0.1,
        p_max=0.10, 
        p_warm_ratio=0.2,
        n_warmup_steps=1000,
        balance_loss_weight=0.01,
        smoothing_loss_weight=0.01,
        future_weight=0.3, 
        min_future_weight=0.1,
        future_temperature=1.0,
        learning_rate=5e-4, 
        **COMMON_CONFIG,
    )
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="The clean implementation of SILN.")

    parser.add_argument("--seed", type=int, default=2026, help="Random seed for reproducibility")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Compute device, e.g. 'cuda:0', 'cuda:1' or 'cpu'.",
    )

    data_group = parser.add_argument_group("Data Configs")
    data_group.add_argument(
        "--dataset",
        type=str,
        default="twitter",
        choices=list(DATASET_CONFIGS.keys()),
        help="Dataset to use for training",
    )
    data_group.add_argument("--batch_size", type=int, default=None, help="Batch size for training")
    data_group.add_argument("--max_len", type=int, default=FIXED_MAX_LEN, help="Maximum length of cascade (fixed)")
    data_group.add_argument("--sample_hop", type=int, default=None, help="K-hop window for interaction construction (offline)")
    data_group.add_argument("--window_size", type=int, default=None, help="Context window size for causal pooling in router")

    data_loader_group = parser.add_argument_group("DataLoader Configs")
    data_loader_group.add_argument("--num_workers", type=int, default=None, help="DataLoader worker processes")

    learning_group = parser.add_argument_group("Learning Configs")
    learning_group.add_argument("--max_epochs", type=int, default=None, help="Maximum number of training epochs")
    learning_group.add_argument("--print_steps", type=int, default=None, help="Number of steps between training metric logs")
    learning_group.add_argument("--learning_rate", type=float, default=None, help="Initial learning rate")
    learning_group.add_argument("--n_warmup_steps", type=int, default=None, help="Warmup steps for LR schedule")
    learning_group.add_argument("--lr_num_cycles", type=float, default=None, help="Cosine LR cycles (default 1.0)")
    learning_group.add_argument("--lr_min", type=float, default=None, help="Minimum LR multiplier for cosine schedule")

    optim_group = parser.add_argument_group("Optimizer Configs")
    optim_group.add_argument("--adam_beta1", type=float, default=None, help="AdamW beta1")
    optim_group.add_argument("--adam_beta2", type=float, default=None, help="AdamW beta2")
    optim_group.add_argument("--adam_eps", type=float, default=None, help="AdamW epsilon")
    optim_group.add_argument("--weight_decay", type=float, default=None, help="AdamW weight decay")

    dyn_group = parser.add_argument_group("Training Dynamics (Dataset-specific)")
    dyn_group.add_argument("--early_stopping_patience", type=int, default=None, help="Early stopping patience (epochs)")
    dyn_group.add_argument("--tau_initial", type=float, default=None, help="Initial Gumbel-Softmax temperature tau")
    dyn_group.add_argument("--tau_min", type=float, default=None, help="Minimum tau during annealing")
    dyn_group.add_argument("--tau_anneal_rate", type=float, default=None, help="Tau anneal rate in exp(-rate * epoch)")
    dyn_group.add_argument("--ortho_loss_weight", type=float, default=None, help="Weight for ortho_loss in total loss")
    dyn_group.add_argument("--balance_loss_weight", type=float, default=None, help="Weight η for router load-balance loss L_act")
    dyn_group.add_argument(
        "--smoothing_loss_weight",
        type=float,
        default=None,
        help="Weight ξ for temporal smoothing loss L_smo (Eq. 14)",
    )
    dyn_group.add_argument("--future_weight", type=float, default=None, help="Initial multi-hop future loss weight")
    dyn_group.add_argument("--future_decay_rate", type=float, default=0.99, help="Decay rate for future loss weight")
    dyn_group.add_argument("--min_future_weight", type=float, default=None, help="Minimum future loss weight")
    dyn_group.add_argument("--future_temperature", type=float, default=None, help="Temperature for future loss soft targets")
    dyn_group.add_argument("--p_max", type=float, default=None, help="Max history masking probability")
    dyn_group.add_argument("--p_warm_ratio", type=float, default=None, help="Warmup ratio for p schedule")

    model_group = parser.add_argument_group("Model Hyperparameters")
    model_group.add_argument("--dropout", type=float, default=None, help="Dropout ratio for model layers")
    model_group.add_argument("--gnn_layers", type=int, default=None, help="Number of GNN layers")
    model_group.add_argument("--dim", type=int, default=None, help="Dimension of embeddings (d)")
    model_group.add_argument("--n_heads", type=int, default=None, help="Number of attention heads (B)")
    model_group.add_argument("--num_anchors", type=int, default=None, help="Number of probe anchors")
    model_group.add_argument("--num_noise_trials", type=int, default=None, help="Number of background noise trials R in consensus probe (paper default: 32)")
    model_group.add_argument("--metric_k", type=int, nargs="+", default=FIXED_METRIC_K, help="K values for evaluation metrics (fixed)")

    checkpoint_group = parser.add_argument_group("Checkpoint Configs")
    checkpoint_group.add_argument("--saved_model_path", type=str, default="checkpoint/", help="Directory to save model checkpoints")
    checkpoint_group.add_argument("--ckpt_file", type=str, default=None, help="Path to save the model checkpoint (optional)")
    checkpoint_group.add_argument("--best_score", type=float, default=0.0, help="Minimum score improvement to save checkpoint")

    return parser.parse_args()


def _set_if_none(args: argparse.Namespace, name: str, value) -> None:
    if getattr(args, name, None) is None:
        setattr(args, name, value)


def setup_info(args: argparse.Namespace) -> None:
    if args.dataset not in DATASET_CONFIGS:
        raise ValueError(
            f"Unsupported dataset: {args.dataset}. Available datasets: {list(DATASET_CONFIGS.keys())}"
        )

    cfg = DATASET_CONFIGS[args.dataset]

    args.user_num = cfg.user_num
    args.window_size = cfg.window_size

    _set_if_none(args, "window_size", cfg.window_size)
    _set_if_none(args, "batch_size", cfg.batch_size)
    _set_if_none(args, "max_epochs", cfg.max_epochs)
    _set_if_none(args, "print_steps", cfg.print_steps)
    _set_if_none(args, "learning_rate", cfg.learning_rate)
    _set_if_none(args, "n_warmup_steps", cfg.n_warmup_steps)
    _set_if_none(args, "early_stopping_patience", cfg.early_stopping_patience)
    _set_if_none(args, "num_workers", cfg.num_workers)
    _set_if_none(args, "sample_hop", cfg.sample_hop)

    _set_if_none(args, "dropout", cfg.dropout)
    _set_if_none(args, "dim", cfg.dim)
    _set_if_none(args, "n_heads", cfg.n_heads)
    _set_if_none(args, "gnn_layers", cfg.gnn_layers)

    _set_if_none(args, "num_anchors", cfg.num_anchors)
    _set_if_none(args, "num_noise_trials", cfg.num_noise_trials)

    _set_if_none(args, "tau_initial", cfg.tau_initial)
    _set_if_none(args, "tau_min", cfg.tau_min)
    _set_if_none(args, "tau_anneal_rate", cfg.tau_anneal_rate)
    _set_if_none(args, "ortho_loss_weight", cfg.ortho_loss_weight)
    _set_if_none(args, "balance_loss_weight", cfg.balance_loss_weight)
    _set_if_none(args, "smoothing_loss_weight", cfg.smoothing_loss_weight)
    _set_if_none(args, "future_weight", cfg.future_weight)
    _set_if_none(args, "min_future_weight", cfg.min_future_weight)
    _set_if_none(args, "future_temperature", cfg.future_temperature)

    _set_if_none(args, "p_max", cfg.p_max)
    _set_if_none(args, "p_warm_ratio", cfg.p_warm_ratio)

    _set_if_none(args, "adam_beta1", cfg.adam_beta1)
    _set_if_none(args, "adam_beta2", cfg.adam_beta2)
    _set_if_none(args, "adam_eps", cfg.adam_eps)
    _set_if_none(args, "weight_decay", cfg.weight_decay)
    _set_if_none(args, "lr_num_cycles", cfg.lr_num_cycles)
    _set_if_none(args, "lr_min", cfg.lr_min)


    base_path = f"dataset/{args.dataset}"
    args.cascade_train_path = f"{base_path}/cascade_train.json"
    args.cascade_valid_path = f"{base_path}/cascade_valid.json"
    args.cascade_test_path = f"{base_path}/cascade_test.json"
    args.graph_path = f"{base_path}/graph.txt"
    args.interaction_path = f"{base_path}/interaction.txt"
    args.social_degree_path = f"{base_path}/graph_degrees.csv"
    args.interaction_degree_path = f"{base_path}/interaction_degrees.csv"
    args.distance_path = f"{base_path}/distance_u8.npz"
    args.saved_log_path = f"logs/{args.dataset}/"
    _set_if_none(args, "ckpt_file", os.path.join(args.saved_model_path, f"{args.dataset}.bin"))
