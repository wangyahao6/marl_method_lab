# IGAPR-AFG on TS5-1M

IGAPR-AFG replaces the Top-1 pair mask with cross-group pairs. Stop and each directional move form individual groups. Attack targets share a group. No-op is excluded. IGAPR-3Family instead groups directional moves together. IGAPR-Random-Matched samples uniformly without replacement from the non-noop, legal, min-Gap-qualified unordered pairs, including within-family pairs. It matches the AFG budget for each recurrent agent decision of its own sampled history and uses a separate random generator.

The engine action layout supplies the action semantics. All three variants share the existing VDN64 training, CPR-Simple win-rate gate and Q refresh, per-history-task sampling, reference normalization, Gap threshold 0.5, and truncated Softplus cutoff 0.5. Omit the protocol selector to use the existing IGAPR-Top1 implementation.

The three protocols are under [igapr_afg](../../configs/continual/action_preference/ts5/igapr_afg/). They use the existing action-set training entry point with the truncated Softplus method and the semantic selector stored in the protocol.

```sh
.venv/bin/python scripts/run.py --suite vdn_action_set --algorithm vdn_1ff \
  --method tkpr_cpr_simple_truncated_softplus \
  --protocol configs/continual/action_preference/ts5/igapr_afg/afg.json \
  --seed 2222 --run-id ts5_igapr_afg_seed2222 \
  --preference-role shared-branch --parent /path/to/archived/A-prefix
```

The TS5 comparison reuses the two archived A prefixes and the two archived Top1 runs. Three new rules branch at B for seeds 2222 and 3535. The count match is conditional on the sampled decision. After training diverges, the two branches can sample different episodes and have different total counts. The training log records selected action-pair family counts and the Random-Matched budget discrepancy for each historical task.
