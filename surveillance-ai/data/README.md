# Datasets

Nothing in here is committed — these folders hold downloaded datasets, which are large and in
most cases not ours to redistribute.

```
data/raw/<dataset>/     downloaded, in YOLO layout: images/ next to labels/
data/merged/<module>/   built by scripts/merge_datasets.py — train/ val/ test/ + data.yaml
```

Which datasets each module wants, and where to get them, is in that module's `config.yaml`
under `datasets:`. Run `py scripts/merge_datasets.py <module> --dry-run` and it prints the
list with the URLs and tells you which are missing.

## Licences

Each source carries `commercial: true|false`. A model trained on a non-commercial dataset
inherits that restriction — `py scripts/status.py` flags which modules are affected. The way
out is always the same: deploy as a trial, collect footage from the site, fine-tune on it
(`scripts/finetune.py`), and ship the fine-tuned weights.

Of everything listed across the modules, **FASDD** (fire/smoke, CC BY 4.0), the Mendeley PPE
sets and CAUCAFall are the ones you can ship from directly.
