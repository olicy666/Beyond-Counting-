"""Analyze BoolGeom evaluation results and produce experiment tables.

Takes one or more results.json files from eval_api.py and produces:
  E1: Table 1 - Main Results
  E2: Figure 2 - Surface-Cause Gap Curve data
  E3: Table 3 - Error Type Decomposition
  E4: Table 4 - 3-View vs 6-View comparison
  E5: Per-count breakdown (supplementary)

Usage:
    python src/analyze_results.py --results results/api_gpt-4o_3view/results.json results/api_gpt-4o_6view/results.json
    python src/analyze_results.py --results results/api_gpt-4o_6view/results.json
    python src/analyze_results.py --dir results/ --patterns "api_*_3view" "api_*_6view"
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


ALL_PROFILES = ["visible_control", "union", "intersection", "difference"]
PROFILE_SHORT = {
    "visible_control": "Visible",
    "union": "Union",
    "intersection": "Intersect",
    "difference": "Difference",
}


def load_results(paths: List[str]) -> List[Dict]:
    all_data = []
    for p in paths:
        with open(p) as f:
            data = json.load(f)
        all_data.append(data)
    return all_data


def classify_error_type(pred: int, y: int, v: int) -> str:
    if pred == y:
        return "correct"
    if pred == v:
        return "visible_collapse"
    if abs(pred - y) == 1:
        return "near_miss"
    if pred < y:
        return "undercount"
    return "overcount"


def table1_main_results(data: Dict) -> str:
    samples = data["sample_predictions"]
    preds = np.array([s["prediction"] for s in samples])
    gts = np.array([s["ground_truth"] for s in samples])
    vis = np.array([s["visible_count"] for s in samples])
    gaps = np.array([s["surface_cause_gap"] for s in samples])
    profiles = [s["profile"] for s in samples]

    lines = []
    lines.append(f"{'='*90}")
    lines.append(f"Table 1: Main Results — {data['model']} | {data['input']}")
    lines.append(f"{'='*90}")
    header = f"{'Profile':<20s} {'n':>5s} {'ACC':>7s} {'MAE':>7s} {'RMSE':>7s} {'OBO':>7s} {'Bias':>7s} {'Collapse':>9s} {'BoolDrop':>9s}"
    lines.append(header)
    lines.append("-" * 90)

    vis_acc = None
    bool_accs = []
    for profile in ALL_PROFILES:
        mask = np.array([p == profile for p in profiles])
        if mask.sum() == 0:
            continue
        p, g, v = preds[mask], gts[mask], vis[mask]
        m = {
            "n": int(mask.sum()),
            "ACC": (p == g).mean(),
            "MAE": np.abs(p - g).mean(),
            "RMSE": np.sqrt(np.mean((p - g) ** 2)),
            "OBO": (np.abs(p - g) <= 1).mean(),
            "Bias": (p - g).mean(),
            "Collapse": (p == v).mean(),
        }
        if profile == "visible_control":
            vis_acc = m["ACC"]
        else:
            bool_accs.append(m["ACC"])
        lines.append(f"{PROFILE_SHORT.get(profile, profile):<20s} {m['n']:5d} {m['ACC']:7.3f} {m['MAE']:7.3f} {m['RMSE']:7.3f} {m['OBO']:7.3f} {m['Bias']:7.3f} {m['Collapse']:9.3f} {'':>9s}")

    bool_mask = np.array([p != "visible_control" for p in profiles])
    if bool_mask.sum() > 0:
        bp, bg, bv = preds[bool_mask], gts[bool_mask], vis[bool_mask]
        bm = {
            "n": int(bool_mask.sum()),
            "ACC": (bp == bg).mean(),
            "MAE": np.abs(bp - bg).mean(),
            "RMSE": np.sqrt(np.mean((bp - bg) ** 2)),
            "OBO": (np.abs(bp - bg) <= 1).mean(),
            "Bias": (bp - bg).mean(),
            "Collapse": (bp == bv).mean(),
        }
        bd = vis_acc - bm["ACC"] if vis_acc is not None else 0.0
        lines.append(f"{'Boolean avg':<20s} {bm['n']:5d} {bm['ACC']:7.3f} {bm['MAE']:7.3f} {bm['RMSE']:7.3f} {bm['OBO']:7.3f} {bm['Bias']:7.3f} {bm['Collapse']:9.3f} {bd:9.3f}")

    ovr = {
        "ACC": (preds == gts).mean(),
        "MAE": np.abs(preds - gts).mean(),
        "RMSE": np.sqrt(np.mean((preds - gts) ** 2)),
        "OBO": (np.abs(preds - gts) <= 1).mean(),
        "Bias": (preds - gts).mean(),
    }
    lines.append(f"{'Overall':<20s} {len(preds):5d} {ovr['ACC']:7.3f} {ovr['MAE']:7.3f} {ovr['RMSE']:7.3f} {ovr['OBO']:7.3f} {ovr['Bias']:7.3f}")
    lines.append("")
    return "\n".join(lines)


def table2_gap_curve(data: Dict) -> str:
    samples = data["sample_predictions"]
    preds = np.array([s["prediction"] for s in samples])
    gts = np.array([s["ground_truth"] for s in samples])
    vis = np.array([s["visible_count"] for s in samples])
    gaps = np.array([s["surface_cause_gap"] for s in samples])
    profiles = [s["profile"] for s in samples]

    lines = []
    lines.append(f"{'='*70}")
    lines.append(f"Figure 2 Data: Surface-Cause Gap Curve — {data['model']} | {data['input']}")
    lines.append(f"{'='*70}")
    header = f"{'Gap':>5s} {'n':>5s} {'ACC':>7s} {'MAE':>7s} {'Collapse':>10s} {'Bias':>7s}"
    lines.append(header)
    lines.append("-" * 70)

    for g_val in sorted(set(gaps)):
        mask = gaps == g_val
        if mask.sum() == 0:
            continue
        p, g, v = preds[mask], gts[mask], vis[mask]
        m = {
            "n": int(mask.sum()),
            "ACC": (p == g).mean(),
            "MAE": np.abs(p - g).mean(),
            "Collapse": (p == v).mean(),
            "Bias": (p - g).mean(),
        }
        lines.append(f"{int(g_val):5d} {m['n']:5d} {m['ACC']:7.3f} {m['MAE']:7.3f} {m['Collapse']:10.3f} {m['Bias']:7.3f}")

    high_mask = gaps >= 2
    if high_mask.sum() > 0:
        hp, hg, hv = preds[high_mask], gts[high_mask], vis[high_mask]
        lines.append(f"{'≥2':>5s} {int(high_mask.sum()):5d} {(hp==hg).mean():7.3f} {np.abs(hp-hg).mean():7.3f} {(hp==hv).mean():10.3f} {(hp-hg).mean():7.3f}")

    lines.append("")
    return "\n".join(lines)


def table3_error_type(data: Dict) -> str:
    samples = data["sample_predictions"]
    bool_samples = [s for s in samples if s["is_boolean"]]
    erroneous = [s for s in bool_samples if s["prediction"] != s["ground_truth"] and s["prediction"] > 0]

    lines = []
    lines.append(f"{'='*60}")
    lines.append(f"Table 3: Error Type Decomposition — {data['model']} | {data['input']}")
    lines.append(f"{'='*60}")

    if not erroneous:
        lines.append("  No Boolean errors found.")
        return "\n".join(lines)

    et_counter = Counter()
    for s in bool_samples:
        if s["prediction"] > 0:
            et = classify_error_type(s["prediction"], s["ground_truth"], s["visible_count"])
            if et != "correct":
                et_counter[et] += 1

    total_errors = sum(et_counter.values())
    lines.append(f"  Boolean samples: {len(bool_samples)}  Errors: {total_errors}")
    lines.append(f"  P(error type | p != y, Boolean):")
    lines.append(f"  {'Error Type':<20s} {'Count':>6s} {'Rate':>7s}")
    lines.append(f"  {'-'*35}")

    for etype in ["visible_collapse", "near_miss", "undercount", "overcount"]:
        cnt = et_counter.get(etype, 0)
        rate = cnt / total_errors if total_errors > 0 else 0.0
        lines.append(f"  {etype:<20s} {cnt:6d} {rate:7.1%}")

    dominant = et_counter.most_common(1)[0][0] if et_counter else "none"
    lines.append(f"\n  Dominant error: {dominant}")

    for profile in ["union", "intersection", "difference"]:
        prof_samples = [s for s in bool_samples if s["profile"] == profile and s["prediction"] > 0]
        prof_err = [s for s in prof_samples if s["prediction"] != s["ground_truth"]]
        if not prof_err:
            continue
        prof_et = Counter()
        for s in prof_samples:
            et = classify_error_type(s["prediction"], s["ground_truth"], s["visible_count"])
            if et != "correct":
                prof_et[et] += 1
        lines.append(f"\n  {PROFILE_SHORT[profile]}:")
        for etype in ["visible_collapse", "near_miss", "undercount", "overcount"]:
            cnt = prof_et.get(etype, 0)
            rate = cnt / len(prof_err) if len(prof_err) > 0 else 0.0
            lines.append(f"    {etype:<20s} {cnt:4d} ({rate:.1%})")

    lines.append("")
    return "\n".join(lines)


def table4_view_comparison(data_3view: Dict, data_6view: Dict) -> str:
    lines = []
    lines.append(f"{'='*70}")
    lines.append(f"Table 4: 3-View vs 6-View Comparison")
    lines.append(f"  Model: {data_3view.get('model', '?')}")
    lines.append(f"{'='*70}")

    def get_profile_metrics(d, profile):
        samples = [s for s in d["sample_predictions"] if s["profile"] == profile and s["prediction"] > 0]
        if not samples:
            return None
        p = np.array([s["prediction"] for s in samples])
        g = np.array([s["ground_truth"] for s in samples])
        v = np.array([s["visible_count"] for s in samples])
        return {
            "n": len(samples),
            "ACC": (p == g).mean(),
            "MAE": np.abs(p - g).mean(),
            "Collapse": (p == v).mean(),
        }

    header = f"{'Profile':<20s} | {'3v ACC':>7s} {'3v MAE':>7s} {'3v Coll':>8s} | {'6v ACC':>7s} {'6v MAE':>7s} {'6v Coll':>8s} | {'dACC':>6s} {'dMAE':>6s} {'dColl':>6s}"
    lines.append(header)
    lines.append("-" * 100)

    for profile in ALL_PROFILES + ["Boolean"]:
        m3 = get_profile_metrics(data_3view, profile if profile != "Boolean" else None)
        m6 = get_profile_metrics(data_6view, profile if profile != "Boolean" else None)

        if profile == "Boolean":
            samples3 = [s for s in data_3view["sample_predictions"] if s["is_boolean"] and s["prediction"] > 0]
            samples6 = [s for s in data_6view["sample_predictions"] if s["is_boolean"] and s["prediction"] > 0]
            if samples3:
                p3 = np.array([s["prediction"] for s in samples3])
                g3 = np.array([s["ground_truth"] for s in samples3])
                v3 = np.array([s["visible_count"] for s in samples3])
                m3 = {"n": len(samples3), "ACC": (p3==g3).mean(), "MAE": np.abs(p3-g3).mean(), "Collapse": (p3==v3).mean()}
            if samples6:
                p6 = np.array([s["prediction"] for s in samples6])
                g6 = np.array([s["ground_truth"] for s in samples6])
                v6 = np.array([s["visible_count"] for s in samples6])
                m6 = {"n": len(samples6), "ACC": (p6==g6).mean(), "MAE": np.abs(p6-g6).mean(), "Collapse": (p6==v6).mean()}

        if m3 and m6:
            dac = m6["ACC"] - m3["ACC"]
            dmae = m3["MAE"] - m6["MAE"]
            dcoll = m3["Collapse"] - m6["Collapse"]
            lines.append(f"{PROFILE_SHORT.get(profile, profile):<20s} | {m3['ACC']:7.3f} {m3['MAE']:7.3f} {m3['Collapse']:8.3f} | {m6['ACC']:7.3f} {m6['MAE']:7.3f} {m6['Collapse']:8.3f} | {dac:+6.3f} {dmae:+6.3f} {dcoll:+6.3f}")

    lines.append("")
    return "\n".join(lines)


def supplementary_per_count(data: Dict) -> str:
    samples = data["sample_predictions"]
    preds = np.array([s["prediction"] for s in samples])
    gts = np.array([s["ground_truth"] for s in samples])
    vis = np.array([s["visible_count"] for s in samples])
    gaps = np.array([s["surface_cause_gap"] for s in samples])
    profiles = [s["profile"] for s in samples]

    lines = []
    lines.append(f"{'='*90}")
    lines.append(f"Supplementary: Per-Count Metrics — {data['model']} | {data['input']}")
    lines.append(f"{'='*90}")
    header = f"{'Count':>5s} {'n':>5s} {'ACC':>7s} {'MAE':>7s} {'RMSE':>7s} {'OBO':>7s} {'Bias':>7s} {'Collapse':>9s}"
    lines.append(header)
    lines.append("-" * 55)

    for cnt in sorted(set(gts)):
        mask = gts == cnt
        if mask.sum() == 0:
            continue
        p, g, v = preds[mask], gts[mask], vis[mask]
        m = {
            "n": int(mask.sum()),
            "ACC": (p == g).mean(),
            "MAE": np.abs(p - g).mean(),
            "RMSE": np.sqrt(np.mean((p - g) ** 2)),
            "OBO": (np.abs(p - g) <= 1).mean(),
            "Bias": (p - g).mean(),
            "Collapse": (p == v).mean(),
        }
        lines.append(f"{int(cnt):5d} {m['n']:5d} {m['ACC']:7.3f} {m['MAE']:7.3f} {m['RMSE']:7.3f} {m['OBO']:7.3f} {m['Bias']:7.3f} {m['Collapse']:9.3f}")

    lines.append("")
    lines.append("Per Profile x Count:")
    lines.append("")

    for profile in ALL_PROFILES:
        pmask = np.array([p == profile for p in profiles])
        if pmask.sum() == 0:
            continue
        lines.append(f"  {PROFILE_SHORT[profile]}:")
        for cnt in sorted(set(gts[pmask])):
            mask = pmask & (gts == cnt)
            if mask.sum() == 0:
                continue
            p, g, v = preds[mask], gts[mask], vis[mask]
            acc = (p == g).mean()
            mae = np.abs(p - g).mean()
            coll = (p == v).mean()
            lines.append(f"    count={int(cnt)}: n={int(mask.sum()):4d}  ACC={acc:.3f}  MAE={mae:.3f}  Collapse={coll:.3f}")
        lines.append("")

    return "\n".join(lines)


def table_difference_deep(data: Dict) -> str:
    samples = [s for s in data["sample_predictions"] if s["profile"] == "difference" and s["prediction"] > 0]
    if not samples:
        return "No difference profile samples found."

    preds = np.array([s["prediction"] for s in samples])
    gts = np.array([s["ground_truth"] for s in samples])
    vis = np.array([s["visible_count"] for s in samples])

    lines = []
    lines.append(f"{'='*60}")
    lines.append(f"Difference Profile Deep Dive — {data['model']} | {data['input']}")
    lines.append(f"{'='*60}")

    acc = (preds == gts).mean()
    mae = np.abs(preds - gts).mean()
    collapse = (preds == vis).mean()
    strict_collapse_mask = (preds == vis) & (gts != vis)
    strict_collapse = strict_collapse_mask.mean()
    under_mask = preds < gts
    mean_undercount = float(np.mean(gts[under_mask] - preds[under_mask])) if under_mask.sum() > 0 else 0.0
    subtractive_miss = under_mask.mean()

    lines.append(f"  n={len(samples)}")
    lines.append(f"  ACC={acc:.3f}  MAE={mae:.3f}")
    lines.append(f"  Collapse Rate (p=v): {collapse:.3f}")
    lines.append(f"  Strict Collapse (p=v & y!=v): {strict_collapse:.3f}")
    lines.append(f"  Subtractive Miss Rate (p<y): {subtractive_miss:.3f}")
    lines.append(f"  Mean Undercount: {mean_undercount:.3f}")
    lines.append("")
    return "\n".join(lines)


def confusion_matrix(data: Dict, by_profile: bool = True) -> str:
    samples = [s for s in data["sample_predictions"] if s["prediction"] > 0]
    preds = np.array([s["prediction"] for s in samples])
    gts = np.array([s["ground_truth"] for s in samples])

    lines = []
    lines.append(f"Confusion Matrix (GT x Pred) — {data['model']} | {data['input']}")
    lines.append("")

    def print_cm(preds_sub, gts_sub, label):
        all_vals = sorted(set(list(gts_sub) + list(preds_sub)))
        lines.append(f"  {label}:")
        header = "GT\\P  " + "  ".join(f"{v:>3d}" for v in all_vals)
        lines.append(f"  {header}")
        for gt_val in all_vals:
            mask = gts_sub == gt_val
            row = f"  {gt_val:>3d}   "
            for pred_val in all_vals:
                cnt = int((preds_sub[mask] == pred_val).sum())
                row += f"  {cnt:>3d}"
            lines.append(row)
        lines.append("")

    if by_profile:
        for profile in ALL_PROFILES:
            pmask = np.array([s["profile"] == profile for s in samples])
            if pmask.sum() == 0:
                continue
            print_cm(preds[pmask], gts[pmask], PROFILE_SHORT[profile])
    else:
        print_cm(preds, gts, "All")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Analyze BoolGeom evaluation results")
    parser.add_argument("--results", nargs="+", required=True, help="Paths to results.json files")
    parser.add_argument("--output-dir", default=None, help="Directory to save analysis JSON")
    args = parser.parse_args()

    all_data = load_results(args.results)

    output_lines = []

    for data in all_data:
        model = data.get("model", "unknown")
        inp = data.get("input", "unknown")
        output_lines.append(f"\n{'#'*70}")
        output_lines.append(f"# Analysis for: {model} | {inp}")
        output_lines.append(f"{'#'*70}\n")

        output_lines.append(table1_main_results(data))
        output_lines.append(table2_gap_curve(data))
        output_lines.append(table3_error_type(data))
        output_lines.append(table_difference_deep(data))
        output_lines.append(supplementary_per_count(data))
        output_lines.append(confusion_matrix(data, by_profile=True))

    results_3v = [d for d in all_data if d.get("input") == "3view"]
    results_6v = [d for d in all_data if d.get("input") == "6view"]

    if results_3v and results_6v:
        models_3v = {d["model"]: d for d in results_3v}
        models_6v = {d["model"]: d for d in results_6v}
        common_models = set(models_3v.keys()) & set(models_6v.keys())
        for model in sorted(common_models):
            output_lines.append(table4_view_comparison(models_3v[model], models_6v[model]))

    report = "\n".join(output_lines)
    print(report)

    if args.output_dir:
        out_path = Path(args.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "analysis_report.txt", "w") as f:
            f.write(report)
        print(f"\nReport saved to {out_path / 'analysis_report.txt'}")


if __name__ == "__main__":
    main()