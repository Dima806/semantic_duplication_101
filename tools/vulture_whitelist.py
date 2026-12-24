# Vulture whitelist: reviewed dead-code false positives.
#
# Vulture scans src/ and app/ statically, so names used only from the notebooks,
# the tests, or `python -m` entry points look unused to it. Each name below was
# hand-checked to be genuinely used somewhere Vulture cannot see. This is NOT a
# blanket silence of the report: add a name only after confirming its real use.
#
# The `_.name` lines mark attributes, dataclass or pydantic fields, properties, and
# enum members as used; bare names mark functions. Vulture reads this file as code,
# so the references here count as uses. Ruff ignores F821/B018 for this file only.

# --- pydantic settings fields and config (read as attributes in notebooks/app) ---
_.dimensions  # EmbeddingSettings.dimensions and FeatureCodeEmbedder.dimensions
_.local_only  # EmbeddingSettings.local_only (the privacy flag)
_.scan  # Settings.scan (Slopo scope: source_dir, exclude)
_.model_config  # pydantic-settings configuration

# --- Slopo report dataclass fields (asserted in tests, shown in nb05) ---
_.start_line
_.end_line
_.number
_.score_low
_.score_high

# --- triage / ignore API surfaced in tests and notebooks ---
_.is_empty  # IgnoreSpec.is_empty
_.REUSE  # Decision.REUSE (part of the decision enum)

# --- Slopo runner, used by nb05 and the tests ---
write_config
run_slopo
parse_report
clusters_to_unit_pairs

# --- evaluation helper used in nb01 and nb03 ---
caught_and_missed

# --- figures, called from the notebooks ---
setup_style
save_json
plot_recall_by_type
plot_precision_recall
plot_token_vs_embedding
plot_embedding_space
plot_score_distribution
plot_triage_outcomes
plot_guardrail_stack
plot_similarity_heatmap
