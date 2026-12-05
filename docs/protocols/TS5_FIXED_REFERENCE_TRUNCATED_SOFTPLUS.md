# TS5-1M fixed-reference truncated Softplus

This ablation uses the exact archived TS5-1M truncated Softplus training revision as its base. The protocol `m05_fixed_reference_archived_prefix.json` sets `reference_q_updates: false`. The A prefix and initial A memory are shared by seed. Each subsequent task still contributes its own successful episodes and initial reference Q when first completed. Historical Q stays fixed after collection.

Use seeds 2222 and 3535, with `--method tkpr_cpr_simple_truncated_softplus --preference-role shared-branch --parent <archived-prefix-run>`. Keep min_gap and margin at 0.5 and sample eight episodes per historical task. The scheduled final evaluation uses 128 episodes per task and the stage-end evaluation seeds.
