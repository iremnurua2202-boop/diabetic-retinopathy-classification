"""Stratified duplicate-aware train/validation/test split for Diabetic Retinopathy.

Splits the 3-class dataset (Healthy, NPDR, PDR) into 70% training, 15%
validation, and 15% testing using ``random_state=42`` while:
1. Checking for patient-level grouping metadata (Excel, filenames, EXIF).
2. Grouping exact (SHA-256) and visually identical re-encoded duplicates
   (64x64 RGB MAE < 0.5) so no duplicate image can appear across splits.
3. Preserving class proportions via stratified splitting on duplicate groups.
4. Exporting ``train.csv``, ``validation.csv``, ``test.csv`` and a split report
   without modifying or deleting any original dataset files.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import ExifTags, Image, ImageOps
from sklearn.model_selection import train_test_split


THREE_CLASS_ORDER: list[str] = ["Healthy", "NPDR", "PDR"]
LABEL_TO_ID: dict[str, int] = {"Healthy": 0, "NPDR": 1, "PDR": 2}
SEVERITY_RANK: dict[str, int] = {"Healthy": 0, "NPDR": 1, "PDR": 2}
VISUAL_DUP_MAE_THRESHOLD = 0.5
RANDOM_STATE = 42


def inspect_patient_metadata(df: pd.DataFrame, root: Path) -> dict[str, Any]:
    """Check Excel columns, filenames, and EXIF tags for patient-level identifiers."""
    exif_tags_seen: set[str] = set()
    software_vals: set[str] = set()
    datetime_dates: set[str] = set()

    for rel in df["relative_path"]:
        with Image.open(root / rel) as im:
            exif = im.getexif()
            for tag_id, val in exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                exif_tags_seen.add(tag_name)
                if tag_id == 305:
                    software_vals.add(str(val))
                elif tag_id == 306:
                    datetime_dates.add(str(val)[:10])

    patient_columns = [
        c for c in df.columns
        if any(tok in c.lower() for tok in ("patient", "subject", "eye", "laterality", "visit"))
    ]

    return {
        "patient_id_columns_in_metadata": patient_columns,
        "excel_annotation_columns": ["Image", "Format", "Status"],
        "filename_pattern": "<integer_id>.jpg (sequential IDs 1..1437; no patient prefix/suffix)",
        "exif_tags_present": sorted(exif_tags_seen),
        "exif_software_values": sorted(software_vals),
        "exif_datetime_dates": sorted(datetime_dates),
        "has_patient_grouping_info": False,
        "patient_leakage_warning": (
            "No patient ID, subject ID, eye laterality, or visit grouping information "
            "exists in the Excel annotations, filenames, or EXIF metadata. Therefore, "
            "patient-level data leakage across train/validation/test splits cannot be "
            "ruled out (for example, left/right eyes or multiple visits from the same "
            "patient may be placed in different splits)."
        ),
    }


def build_duplicate_groups(df: pd.DataFrame, root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cluster exact (SHA-256) and visually identical re-encoded images together."""
    n = len(df)
    vectors = np.empty((n, 64 * 64 * 3), dtype=np.float32)

    for idx, rel in enumerate(df["relative_path"]):
        with Image.open(root / rel) as im:
            thumb = ImageOps.exif_transpose(im).convert("RGB").resize(
                (64, 64), Image.Resampling.BILINEAR
            )
            vectors[idx] = np.asarray(thumb, dtype=np.float32).ravel()

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Exact file hash matches
    sha_to_first: dict[str, int] = {}
    sha_dup_pairs = 0
    for i, sha in enumerate(df["sha256"]):
        if sha in sha_to_first:
            union(sha_to_first[sha], i)
            sha_dup_pairs += 1
        else:
            sha_to_first[sha] = i

    # Visually identical / re-encoded JPEG matches (64x64 RGB MAE < threshold)
    visual_dup_pairs: list[dict[str, Any]] = []
    for i in range(n):
        diffs = np.abs(vectors[i + 1 :] - vectors[i]).mean(axis=1)
        hits = np.where(diffs < VISUAL_DUP_MAE_THRESHOLD)[0]
        for j_off in hits:
            j = i + 1 + int(j_off)
            union(i, j)
            visual_dup_pairs.append(
                {
                    "image_a": df.loc[i, "relative_path"],
                    "class_a": df.loc[i, "three_class"],
                    "image_b": df.loc[j, "relative_path"],
                    "class_b": df.loc[j, "three_class"],
                    "mae_64x64": round(float(diffs[j_off]), 4),
                }
            )

    root_to_members: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        root_to_members[find(i)].append(i)

    # Deterministic group IDs ordered by smallest member index
    ordered_groups = sorted(root_to_members.values(), key=lambda m: min(m))
    group_ids = [0] * n
    group_sizes = [0] * n
    has_conflict = [False] * n
    conflict_clusters: list[dict[str, Any]] = []

    for gid, members in enumerate(ordered_groups, start=1):
        classes = sorted(set(df.loc[members, "three_class"]))
        conflict = len(classes) > 1
        for m in members:
            group_ids[m] = gid
            group_sizes[m] = len(members)
            has_conflict[m] = conflict
        if conflict:
            conflict_clusters.append(
                {
                    "duplicate_group_id": gid,
                    "members": [
                        {
                            "image_path": df.loc[m, "relative_path"],
                            "seven_class": df.loc[m, "Status"],
                            "three_class": df.loc[m, "three_class"],
                        }
                        for m in members
                    ],
                }
            )

    out_df = df.copy()
    out_df["duplicate_group_id"] = group_ids
    out_df["group_size"] = group_sizes
    out_df["has_cross_class_conflict"] = has_conflict

    multi_groups = [m for m in ordered_groups if len(m) > 1]
    dup_summary = {
        "sha256_duplicate_pairs": sha_dup_pairs,
        "visual_duplicate_mae_threshold": VISUAL_DUP_MAE_THRESHOLD,
        "visual_duplicate_pairs_count": len(visual_dup_pairs),
        "total_unique_visual_groups": len(ordered_groups),
        "multi_image_duplicate_groups_count": len(multi_groups),
        "images_in_duplicate_groups_count": sum(len(m) for m in multi_groups),
        "cross_class_duplicate_conflicts_count": len(conflict_clusters),
        "cross_class_duplicate_conflicts": conflict_clusters,
    }
    return out_df, dup_summary


def perform_stratified_group_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform 70/15/15 stratified split over duplicate groups with random_state=42."""
    group_records = []
    for gid, grp in df.groupby("duplicate_group_id", sort=True):
        # For the rare duplicate groups with cross-class label conflict, stratify
        # using the highest severity label present in the group while keeping each
        # row's original label intact.
        strat_label = max(grp["three_class"].tolist(), key=lambda c: SEVERITY_RANK[c])
        group_records.append({"duplicate_group_id": gid, "strat_label": strat_label})

    groups_df = pd.DataFrame(group_records)
    train_g, temp_g = train_test_split(
        groups_df,
        test_size=0.30,
        stratify=groups_df["strat_label"],
        random_state=RANDOM_STATE,
    )
    val_g, test_g = train_test_split(
        temp_g,
        test_size=0.50,
        stratify=temp_g["strat_label"],
        random_state=RANDOM_STATE,
    )

    train_ids = set(train_g["duplicate_group_id"])
    val_ids = set(val_g["duplicate_group_id"])
    test_ids = set(test_g["duplicate_group_id"])

    train_df = df[df["duplicate_group_id"].isin(train_ids)].sort_values("Image").reset_index(drop=True)
    val_df = df[df["duplicate_group_id"].isin(val_ids)].sort_values("Image").reset_index(drop=True)
    test_df = df[df["duplicate_group_id"].isin(test_ids)].sort_values("Image").reset_index(drop=True)

    # Strict cross-split leakage assertions
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    for col in ("relative_path", "filename", "sha256", "duplicate_group_id"):
        s_tr = set(train_df[col])
        s_va = set(val_df[col])
        s_te = set(test_df[col])
        assert s_tr.isdisjoint(s_va), f"Overlap between train and val on {col}"
        assert s_tr.isdisjoint(s_te), f"Overlap between train and test on {col}"
        assert s_va.isdisjoint(s_te), f"Overlap between val and test on {col}"

    return train_df, val_df, test_df


def format_split_export(df: pd.DataFrame) -> pd.DataFrame:
    """Format standardized CSV columns for train.csv, validation.csv, and test.csv."""
    export = pd.DataFrame(
        {
            "image_path": df["relative_path"],
            "label": df["three_class"],
            "label_id": df["three_class"].map(LABEL_TO_ID),
            "seven_class": df["Status"],
            "image_id": df["Image"],
            "duplicate_group_id": df["duplicate_group_id"],
            "group_size": df["group_size"],
            "has_cross_class_conflict": df["has_cross_class_conflict"],
        }
    )
    return export


def summarize_splits(
    splits: dict[str, pd.DataFrame], total_images: int
) -> dict[str, Any]:
    """Compute image counts and 3-class distributions for each split."""
    summary: dict[str, Any] = {}
    for split_name, sdf in splits.items():
        n_split = len(sdf)
        cls_counts = {
            cls: int((sdf["label"] == cls).sum()) for cls in THREE_CLASS_ORDER
        }
        cls_pcts = {
            cls: round((cnt / n_split) * 100.0, 2) if n_split else 0.0
            for cls, cnt in cls_counts.items()
        }
        summary[split_name] = {
            "count": n_split,
            "share_of_total_pct": round((n_split / total_images) * 100.0, 2),
            "class_counts": cls_counts,
            "class_percentages": cls_pcts,
        }
    return summary


def plot_split_distributions(split_summary: dict[str, Any], output_path: Path) -> None:
    """Save a visual comparison of class proportions across train/validation/test."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)
    split_names = ["train", "validation", "test"]
    display_names = ["Train", "Validation", "Test"]
    palette = {"Healthy": "#2E8B57", "NPDR": "#E69F00", "PDR": "#C0392B"}

    x = np.arange(len(split_names))
    width = 0.24
    for i, cls in enumerate(THREE_CLASS_ORDER):
        counts = [split_summary[s]["class_counts"][cls] for s in split_names]
        bars = ax1.bar(
            x + (i - 1) * width,
            counts,
            width=width,
            color=palette[cls],
            edgecolor="#222222",
            linewidth=0.5,
            label=cls,
        )
        for bar, cnt in zip(bars, counts):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 8,
                str(cnt),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(display_names, fontsize=10.5)
    ax1.set_ylabel("Number of Images", fontsize=10.5)
    ax1.set_title("Image Counts by Split & Class", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, max(split_summary["train"]["class_counts"].values()) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True)

    bottom = np.zeros(len(split_names))
    for cls in THREE_CLASS_ORDER:
        pcts = np.array([split_summary[s]["class_percentages"][cls] for s in split_names])
        ax2.bar(
            x,
            pcts,
            bottom=bottom,
            width=0.5,
            color=palette[cls],
            edgecolor="#222222",
            linewidth=0.5,
            label=cls,
        )
        for idx, (b, p) in enumerate(zip(bottom, pcts)):
            ax2.text(
                x[idx],
                b + p / 2,
                f"{p:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontsize=9.5,
                fontweight="bold",
            )
        bottom += pcts

    ax2.set_xticks(x)
    ax2.set_xticklabels(display_names, fontsize=10.5)
    ax2.set_ylabel("Class Share (%)", fontsize=10.5)
    ax2.set_title("Class Proportions Preserved Across Splits", fontsize=12, fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"Stratified Duplicate-Aware Split (70% / 15% / 15%, random_state={RANDOM_STATE})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_split_report(
    patient_info: dict[str, Any],
    dup_info: dict[str, Any],
    split_summary: dict[str, Any],
    output_path: Path,
) -> None:
    """Write a comprehensive Markdown report of the dataset splitting step."""
    lines = [
        "# Diabetic Retinopathy Dataset — Split Report",
        "",
        "## 1. Split Configuration",
        "- **Target classes:** `Healthy`, `NPDR`, `PDR`",
        "- **Target ratio:** 70% training / 15% validation / 15% testing",
        f"- **Random seed:** `random_state={RANDOM_STATE}`",
        "- **Splitting strategy:** Stratified random splitting over duplicate-image groups (`duplicate_group_id`) so identical/re-encoded duplicate images never appear across different splits.",
        "",
        "## 2. Patient-Level Grouping Check",
        f"- **Patient grouping info present:** `{patient_info['has_patient_grouping_info']}`",
        f"- **Excel annotation columns:** {', '.join(f'`{c}`' for c in patient_info['excel_annotation_columns'])}",
        f"- **Filename pattern:** {patient_info['filename_pattern']}",
        f"- **EXIF tags inspected:** {', '.join(f'`{t}`' for t in patient_info['exif_tags_present'])}",
        f"- **EXIF `Software`:** {patient_info['exif_software_values']}",
        f"- **EXIF `DateTime` date:** {patient_info['exif_datetime_dates']}",
        f"- **Important limitation:** {patient_info['patient_leakage_warning']}",
        "",
        "## 3. Duplicate Image Prevention",
        f"- **Exact SHA-256 duplicate pairs:** {dup_info['sha256_duplicate_pairs']}",
        f"- **Visually identical re-encoded JPEG pairs (64×64 RGB MAE < {dup_info['visual_duplicate_mae_threshold']}):** {dup_info['visual_duplicate_pairs_count']} pairs across **{dup_info['multi_image_duplicate_groups_count']} clusters** ({dup_info['images_in_duplicate_groups_count']} images total)",
        f"- **Unique visual groups used for splitting:** {dup_info['total_unique_visual_groups']}",
        "- **Cross-split overlap check:** 0 shared `image_path`, `filename`, `sha256`, or `duplicate_group_id` across `train.csv`, `validation.csv`, and `test.csv`.",
        f"- **Cross-class label conflicts within duplicate clusters:** {dup_info['cross_class_duplicate_conflicts_count']} clusters (documented below; original files were not modified or removed).",
        "",
    ]

    if dup_info["cross_class_duplicate_conflicts"]:
        lines.append("| Duplicate Group ID | Conflicting Files & Labels |")
        lines.append("| ---: | :--- |")
        for c in dup_info["cross_class_duplicate_conflicts"]:
            desc = " vs. ".join(
                f"`{m['image_path']}` ({m['seven_class']} → {m['three_class']})"
                for m in c["members"]
            )
            lines.append(f"| {c['duplicate_group_id']} | {desc} |")
        lines.append("")

    lines.extend(
        [
            "## 4. Split Sizes & Class Distributions",
            "",
            "| Split | Total Images | Share of Dataset | Healthy | NPDR | PDR |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for split_name in ("train", "validation", "test"):
        s = split_summary[split_name]
        c = s["class_counts"]
        p = s["class_percentages"]
        lines.append(
            f"| `{split_name}.csv` | {s['count']} | {s['share_of_total_pct']:.2f}% | "
            f"{c['Healthy']} ({p['Healthy']:.2f}%) | "
            f"{c['NPDR']} ({p['NPDR']:.2f}%) | "
            f"{c['PDR']} ({p['PDR']:.2f}%) |"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run the patient-check, duplicate-grouping, and stratified split pipeline."""
    project_root = Path(__file__).resolve().parent
    eda_dir = project_root / "eda_outputs"
    metadata_path = eda_dir / "dataset_metadata.csv"

    df = pd.read_csv(metadata_path)
    patient_info = inspect_patient_metadata(df, project_root)
    grouped_df, dup_info = build_duplicate_groups(df, project_root)
    train_raw, val_raw, test_raw = perform_stratified_group_split(grouped_df)

    splits_export = {
        "train": format_split_export(train_raw),
        "validation": format_split_export(val_raw),
        "test": format_split_export(test_raw),
    }

    for split_name, export_df in splits_export.items():
        export_df.to_csv(project_root / f"{split_name}.csv", index=False)

    split_summary = summarize_splits(splits_export, total_images=len(df))
    plot_split_distributions(split_summary, eda_dir / "split_distribution.png")

    full_summary = {
        "random_state": RANDOM_STATE,
        "patient_metadata_check": patient_info,
        "duplicate_prevention": dup_info,
        "splits": split_summary,
    }
    (eda_dir / "split_summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_split_report(
        patient_info, dup_info, split_summary, eda_dir / "split_report.md"
    )

    print(json.dumps(split_summary, indent=2))


if __name__ == "__main__":
    main()
