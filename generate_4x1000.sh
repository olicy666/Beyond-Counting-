#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${1:-${SCRIPT_DIR}/data/boolgeom-4x1000}"
PYTHON="python3"

PROFILES=(visible_control union intersection difference)
SEEDS=(1 1001 2001 3001)
N_SAMPLES=1000

RESUME_FLAG=""
if [ "${RESUME:-0}" = "1" ]; then
    RESUME_FLAG="--resume"
fi

COMMON_ARGS=(
    --samples-per-profile "$N_SAMPLES"
    --n-points 32768
    --point-size 3
    
    $RESUME_FLAG
)

for i in "${!PROFILES[@]}"; do
    profile="${PROFILES[$i]}"
    seed="${SEEDS[$i]}"
    echo "========================================="
    echo "Generating profile: ${profile}  seed: ${seed}  samples: ${N_SAMPLES}"
    echo "========================================="
    "$PYTHON" "${SCRIPT_DIR}/src/generate_boolgeom_dataset.py" \
        --output "${OUTPUT_DIR}/${profile}" \
        --profiles "${profile}" \
        --seed "${seed}" \
        "${COMMON_ARGS[@]}"
    echo ""
done

echo "========================================="
echo "Merging dataset index ..."
echo "========================================="

"$PYTHON" - "$OUTPUT_DIR" <<'MERGE_SCRIPT'
import json
from pathlib import Path
import sys

output_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/boolgeom-4x1000")
profiles = ["visible_control", "union", "intersection", "difference"]
seeds = [1, 1001, 2001, 3001]

all_samples = []
for profile, seed in zip(profiles, seeds):
    index_path = output_dir / profile / "dataset_index.json"
    if not index_path.exists():
        print(f"WARNING: {index_path} not found, skipping")
        continue
    with index_path.open() as f:
        data = json.load(f)
    all_samples.extend(data["samples"])

merged_index = {
    "dataset_name": "BoolGeom-Visual-Abduction-4x1000",
    "schema_version": "boolgeom_meta_v1",
    "description": "4 profiles x 1000 samples, batch_size=20, seed_base per profile, seed = seed_base + batch_index.",
    "seed_strategy": "batch_20_sequential",
    "seeds_per_profile": {p: s for p, s in zip(profiles, seeds)},
    "split": "train",
    "profiles": profiles,
    "total_samples": len(all_samples),
    "samples_per_profile": 1000,
    "samples": all_samples,
}

merged_path = output_dir / "dataset_index.json"
with merged_path.open("w") as f:
    json.dump(merged_index, f, indent=2)
print(f"Merged index saved to {merged_path} ({len(all_samples)} samples)")
MERGE_SCRIPT

echo ""
echo "All done! Output in: ${OUTPUT_DIR}"