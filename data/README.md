# Data

This directory is for generated BoolGeom datasets. Generated sample folders are not tracked.

## Expected Dataset Layout

```text
data/boolgeom-v1/
├── dataset_index.json
├── visible_control/
│   └── sample_000001/
│       ├── meta.json
│       ├── point_cloud.ply
│       ├── point_cloud_perturbed.ply
│       ├── single_view.png
│       ├── single_view_pc.png
│       └── single_view_perturbed.png
├── union/
├── intersection/
└── difference/
```

Boolean samples include `image_3view.png`, `image_6view.png`, clean point-cloud renders, perturbed renders, and `point_cloud_components.ply`.

## Generate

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
