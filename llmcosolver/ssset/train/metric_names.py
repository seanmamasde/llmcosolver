"""Descriptive W&B auto-chart names; distinct populations never reuse a series."""

POLICY_METRICS = {
    "policy_clip_fraction": "policy_grpo/clipped_action_token_fraction_global",
    "policy_surrogate_loss": "policy_grpo/surrogate_loss_action_token_mean_global",
    "kl_divergence_to_base_reference": "policy_grpo/kl_to_frozen_base_action_token_mean_global",
    "imitation_loss": "policy_imitation/positive_solver_action_ce_token_mean_global",
    "grpo_tokens_used": "policy_grpo/action_tokens_used_global",
    "imitation_tokens_used": "policy_imitation/action_tokens_used_global",
    "grpo_examples_used": "policy_grpo/action_examples_used_global",
    "imitation_examples_used": "policy_imitation/action_examples_used_global",
    "training_examples_used": "optimization/action_examples_used_global",
    "gradient_global_norm": "optimization/preclip_gradient_norm_rank_mean",
    "learning_rate": "optimization/learning_rate",
    "step_seconds": "timing/main_rank_search_update_seconds_excluding_checkpoint",
    "achieved_ratio_ema": "sampler/best_seen_ratio_ema_global",
    "root_difficulty_signal_mean": "sampler/root_gap_ema_mean",
    "root_difficulty_signal_max": "sampler/root_gap_ema_max",
    "sft_loss": "policy_sft/action_token_cross_entropy",
}

TREE_METRICS = {
    "total_nodes": "shape/node_count",
    "tree_average_branching_factor": "shape/children_per_expanded_node",
    "tree_mean_node_depth": "shape/mean_node_depth",
    "tree_max_depth": "shape/max_depth",
    "tree_mean_leaf_depth": "shape/mean_leaf_depth",
    "invalid_json_action_rate": "proposals/invalid_json_fraction",
    "duplicate_sample_fraction": "proposals/duplicate_or_previously_seen_fraction",
    "raw_proposal_count": "proposals/raw_count",
    "remove_action_usage_fraction": "edges/remove_fraction_including_solver_proposals",
    "forced_children_fraction": "edges/solver_injected_fraction_at_creation",
    "noop_action_fraction": "edges/rejected_menu_index_fraction",
    "done_while_addable_violation_rate": "edges/premature_done_fraction",
    "zero_variance_group_fraction": "learning/zero_variance_observed_group_fraction",
    "grpo_group_count": "learning/observed_group_count",
    "zero_variance_grpo_group_count": "learning/zero_variance_observed_group_count",
    "grpo_samples": "learning/grpo_action_count_before_subsampling",
    "imitation_samples": "learning/positive_imitation_action_count_before_subsampling",
}

METRIC_DEFINITIONS = {
    "progress/rollout_round": "Completed search/update round; one round may have zero or multiple optimizer steps.",
    "search/*": "Training roots across all ranks, equally weighted per root; sampled root mix can change.",
    "probe_train_fixed/*": "Fixed roots drawn from training data, evaluated before this round's update; not held-out.",
    "probe_train_fixed/policy_completed_round": "Checkpoint round actually evaluated, independent of logging round.",
    "policy_grpo/*": "Observed action samples under search-guided selection, excluding synthetic actions.",
    "policy_imitation/*": "Separate weighted CE on positive solver-generated actions; not an on-policy objective.",
    "policy_grpo/kl_to_frozen_base_action_token_mean_global": "k3 estimate over GRPO action tokens across ranks and update epochs; zero when KL is disabled.",
    "search/quality/best_seen_gap_mean_over_roots": "Mean (target - largest actual visited set)/target; no greedy completion.",
    "search/quality/best_seen_first_depth_mean_over_roots": "Minimum action depth attaining the largest actual set; not UCB expansion order.",
}


def wandb_metrics(metrics):
    """Use descriptive series keys as default chart titles, grouped by objective."""
    result = {}
    for key, value in metrics.items():
        if key.startswith("t_"):
            name = "timing/main_rank_" + key[2:] + "_seconds"
        elif "/" in key:
            name = key
        else:
            name = POLICY_METRICS.get(key, "diagnostics/" + key)
        result[name] = value
    return result
