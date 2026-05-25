# Results

This directory is for generated evaluation outputs. Result folders are not tracked.

Suggested layout:

```text
results/
├── baselines/
│   └── baseline_results.json
├── vlm_image_3view/
│   └── vlm_results.json
├── vlm_image_6view/
│   └── vlm_results.json
├── vlm_image_6view_pc/
│   └── vlm_results.json
└── vlm_image_6view_perturbed/
    └── vlm_results.json
```

The paper tables are computed from the saved prediction files plus the dataset metadata.
