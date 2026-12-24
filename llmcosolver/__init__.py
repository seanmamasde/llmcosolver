"""Lean research API: extremal environments in, verified tree-search solutions out."""

from .api import Environment, Policy, Proposal, SearchConfig
from .policies import CallablePolicy, GreedyPolicy, RandomPolicy
from .search import SearchResult, TreeSearch, search
from .learning import LossConfig
from .training import Trainer, TrainConfig
from .backends import TransformersPolicy, VllmPolicy
from .experiment import train, inspect_training
from .witness import export_witness

__version__ = "0.1.0"
__all__ = [
    "Environment",
    "Policy",
    "Proposal",
    "SearchConfig",
    "SearchResult",
    "TreeSearch",
    "search",
    "RandomPolicy",
    "GreedyPolicy",
    "CallablePolicy",
    "LossConfig",
    "Trainer",
    "TrainConfig",
    "TransformersPolicy",
    "VllmPolicy",
    "train",
    "inspect_training",
    "export_witness",
]
