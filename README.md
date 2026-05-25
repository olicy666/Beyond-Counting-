# Counting Beyond What Is Seen

Code and paper draft for studying latent geometry enumeration in vision-language models. BoolGeom asks models to count the primitive solids that generated a visible 3D surface, rather than only counting visible components.

## Repository Structure

```text
countv1/
├── src/
│   ├── generate_boolgeom_dataset.py  # Dataset generator
│   ├── csg_core.py                   # CSG tree and primitive definitions
│   ├── csg_sampling.py               # Surface sampling and geometry utilities
│   ├── csg_mesh.py                   # Grid-based surface sampling
│   ├── csg_render.py                 # SDF rendering
│   ├── multiview_renderer.py         # Point-cloud rendering
│   ├── evaluate_baselines.py         # Point-cloud baselines
│   └── vlm_evaluate.py               # VLM evaluation
├── paper/
│   ├── main.tex                      # AAAI paper draft
│   ├── aaai2026.sty
│   ├── aaai2026.bst
│   └── references.bib
├── data/
│   └── README.md
├── results/
│   └── README.md
├── EXPERIMENT_PLAN.md
└── PROJECT_HANDOFF.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Generate Dataset

Smoke test:

```bash
python3 src/generate_boolgeom_dataset.py \
  --output data/boolgeom-smoke \
  --smoke
```

Full experimental dataset:

```bash
python3 src/generate_boolgeom_dataset.py \
  --output data/boolgeom-v1 \
  --profiles visible_control,union,intersection,difference \
  --samples-per-profile 1000 \
  --min-count 2 \
  --max-count 4 \
  --n-points 8192 \
  --img-size 224 \
  --mesh-resolution 96 \
  --seed 42
```

Generated datasets are ignored by git. Each dataset has a `dataset_index.json` and per-sample `meta.json` files.

## Evaluate

Point-cloud baselines:

```bash
python3 src/evaluate_baselines.py \
  --dataset data/boolgeom-v1 \
  --output results/baselines
```

VLM evaluation:

```bash
python3 src/vlm_evaluate.py \
  --dataset data/boolgeom-v1 \
  --input image_6view \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --output results/vlm_image_6view
```

Useful VLM inputs include `image_3view`, `image_6view`, `image_6view_pc`, and `image_6view_perturbed`.

## Paper

The active paper source is `paper/main.tex`. It uses the AAAI style files in `paper/` and is intended to compile directly on Overleaf.
