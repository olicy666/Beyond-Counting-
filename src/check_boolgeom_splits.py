"""Audit BoolGeom train/validation split format, independence, and distributions."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List


def load_index(dataset: Path) -> Dict:
    with (dataset / "dataset_index.json").open("r", encoding="utf-8") as f:
        return json.load(f)


TRAINING_MODE = "train"
TRAINING_SCHEMA = "boolgeom_train_meta_v1"


def sample_id_key(sample: Dict) -> str:
    return f"{sample['profile']['id']}::{sample['sample_id']}"


def sample_seed(sample: Dict) -> int:
    return int(sample.get("generation", {}).get("seed", -1))


def generation_key(sample: Dict) -> str:
    return f"{sample['profile']['id']}::seed_{sample_seed(sample)}"


def distribution(samples: List[Dict], field: str) -> Dict[str, int]:
    if field == "profile":
        values = [s["profile"]["id"] for s in samples]
    elif field == "count":
        values = [int(s["targets"]["latent_primitive_count"]) for s in samples]
    elif field == "gap":
        values = [int(s["targets"]["surface_cause_gap"]) for s in samples]
    else:
        raise ValueError(field)
    return dict(sorted(Counter(values).items(), key=lambda kv: str(kv[0])))


def overlap_report(train_samples: List[Dict], val_samples: List[Dict]) -> Dict:
    train_sample_ids = {sample_id_key(s) for s in train_samples}
    val_sample_ids = {sample_id_key(s) for s in val_samples}
    train_generation_keys = {generation_key(s) for s in train_samples if sample_seed(s) != -1}
    val_generation_keys = {generation_key(s) for s in val_samples if sample_seed(s) != -1}
    train_seeds = {sample_seed(s) for s in train_samples}
    val_seeds = {sample_seed(s) for s in val_samples}
    train_seeds.discard(-1)
    val_seeds.discard(-1)
    return {
        "sample_id_overlap": sorted(train_sample_ids & val_sample_ids)[:20],
        "sample_id_overlap_count": len(train_sample_ids & val_sample_ids),
        "sample_id_overlap_note": "Expected when train/val are generated into separate directories.",
        "generation_key_overlap": sorted(train_generation_keys & val_generation_keys)[:20],
        "generation_key_overlap_count": len(train_generation_keys & val_generation_keys),
        "seed_overlap": sorted(train_seeds & val_seeds)[:20],
        "seed_overlap_count": len(train_seeds & val_seeds),
    }


def training_format_errors(index: Dict, label: str) -> List[str]:
    errors = []
    if index.get("mode") != TRAINING_MODE:
        errors.append(f"{label} mode is {index.get('mode')!r}, expected {TRAINING_MODE!r}")
    if index.get("metadata_schema") != TRAINING_SCHEMA:
        errors.append(
            f"{label} metadata_schema is {index.get('metadata_schema')!r}, expected {TRAINING_SCHEMA!r}"
        )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Check BoolGeom train/val split independence")
    parser.add_argument("--train", required=True, help="Train dataset directory")
    parser.add_argument("--val", required=True, help="Validation dataset directory")
    parser.add_argument("--output", default=None, help="Optional JSON report path")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit nonzero on seed/generation overlap or non-training-format train/val data",
    )
    args = parser.parse_args()

    train_index = load_index(Path(args.train))
    val_index = load_index(Path(args.val))
    train_samples = train_index["samples"]
    val_samples = val_index["samples"]
    report = {
        "train": {
            "dataset": args.train,
            "n": len(train_samples),
            "mode": train_index.get("mode"),
            "metadata_schema": train_index.get("metadata_schema"),
            "seed_base": train_index.get("seed_base"),
            "profiles": distribution(train_samples, "profile"),
            "latent_counts": distribution(train_samples, "count"),
            "gaps": distribution(train_samples, "gap"),
        },
        "val": {
            "dataset": args.val,
            "n": len(val_samples),
            "mode": val_index.get("mode"),
            "metadata_schema": val_index.get("metadata_schema"),
            "seed_base": val_index.get("seed_base"),
            "profiles": distribution(val_samples, "profile"),
            "latent_counts": distribution(val_samples, "count"),
            "gaps": distribution(val_samples, "gap"),
        },
        "overlap": overlap_report(train_samples, val_samples),
    }
    report["format_errors"] = training_format_errors(train_index, "train") + training_format_errors(
        val_index, "val"
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    if args.strict and (
        report["format_errors"]
        or report["overlap"]["generation_key_overlap_count"] > 0
        or report["overlap"]["seed_overlap_count"] > 0
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
