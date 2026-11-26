"""Exploratory Data Analysis (EDA) for the Diabetic Retinopathy fundus dataset.

Reads the original Excel annotation file and image folders in read-only mode
without modifying or deleting any dataset files, and writes structured analysis
outputs and visualizations into ``eda_outputs/``.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps


EXCEL_FILENAME = "Annotations of the classifications.xlsx"
OUTPUT_DIRNAME = "eda_outputs"

SEVEN_CLASS_FOLDERS: list[tuple[str, str]] = [
    ("1. No DR signs", "No DR signs"),
    ("2. Mild (or early) NPDR", "Mild (or early) NPDR"),
    ("3. Moderate NPDR", "Moderate NPDR"),
    ("4. Severe NPDR", "Severe NPDR"),
    ("5. Very Severe NPDR", "Very Severe NPDR"),
    ("6. PDR", "PDR"),
    ("7. Advanced PDR", "Advanced PDR"),
]

SEVEN_CLASS_ORDER: list[str] = [label for _, label in SEVEN_CLASS_FOLDERS]
FOLDER_TO_CLASS: dict[str, str] = dict(SEVEN_CLASS_FOLDERS)

THREE_CLASS_MAPPING: dict[str, str] = {
    "No DR signs": "Healthy",
    "Mild (or early) NPDR": "NPDR",
    "Moderate NPDR": "NPDR",
    "Severe NPDR": "NPDR",
    "Very Severe NPDR": "NPDR",
    "PDR": "PDR",
    "Advanced PDR": "PDR",
}
THREE_CLASS_ORDER: list[str] = ["Healthy", "NPDR", "PDR"]


def _col_letters_to_index(col_letters: str) -> int:
    """Convert Excel column letters (e.g. 'A', 'AB') to a zero-based index."""
    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def load_excel_annotations(excel_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the Excel annotation workbook into a DataFrame and return sheet metadata.

    Uses ``pandas.read_excel`` with ``openpyxl`` when available, falling back to
    the standard library ``zipfile`` + ``xml.etree.ElementTree`` parser so the
    script runs even without optional Excel dependencies.
    """
    try:
        import openpyxl  # noqa: F401

        xl = pd.ExcelFile(excel_path, engine="openpyxl")
        sheet_names = xl.sheet_names
        df = xl.parse(sheet_names[0], dtype=str)
        loader = "pandas+openpyxl"
    except ImportError:
        ns_uri = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
        ns = {"s": ns_uri}
        with zipfile.ZipFile(excel_path) as zf:
            wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
            sheet_names = [
                s.attrib.get("name", "")
                for s in wb_root.findall(".//s:sheet", ns)
            ]

            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in zf.namelist():
                ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in ss_root.findall("s:si", ns):
                    shared_strings.append(
                        "".join(t.text or "" for t in si.iter(f"{{{ns_uri}}}t"))
                    )

            ws_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
            parsed_rows: list[list[str | None]] = []
            for row_el in ws_root.findall(".//s:row", ns):
                cells: dict[int, str | None] = {}
                for cell in row_el.findall("s:c", ns):
                    ref = cell.attrib.get("r", "")
                    match = re.match(r"([A-Za-z]+)", ref)
                    col_idx = (
                        _col_letters_to_index(match.group(1))
                        if match
                        else len(cells)
                    )
                    cell_type = cell.attrib.get("t")
                    val_el = cell.find("s:v", ns)
                    inline_el = cell.find("s:is", ns)
                    if cell_type == "s" and val_el is not None and val_el.text is not None:
                        val = shared_strings[int(val_el.text)]
                    elif cell_type == "inlineStr" and inline_el is not None:
                        val = "".join(
                            t.text or "" for t in inline_el.iter(f"{{{ns_uri}}}t")
                        )
                    elif val_el is not None:
                        val = val_el.text
                    else:
                        val = None
                    cells[col_idx] = val

                if cells:
                    max_col = max(cells.keys())
                    parsed_rows.append([cells.get(i) for i in range(max_col + 1)])

        header = [str(h) if h is not None else f"col_{i}" for i, h in enumerate(parsed_rows[0])]
        width = len(header)
        data_rows = [
            (r + [None] * (width - len(r)))[:width] for r in parsed_rows[1:]
        ]
        df = pd.DataFrame(data_rows, columns=header)
        loader = "stdlib_zipfile_xml"

    meta = {
        "file_name": excel_path.name,
        "file_size_bytes": excel_path.stat().st_size,
        "sheet_names": sheet_names,
        "active_sheet": sheet_names[0] if sheet_names else None,
        "loader_used": loader,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "sample_head": df.head(5).to_dict(orient="records"),
        "sample_tail": df.tail(5).to_dict(orient="records"),
    }
    return df, meta


def inspect_excel_quality(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize string fields and check missing values, whitespace, and duplicates."""
    clean_df = df.copy()
    whitespace_issues: dict[str, int] = {}

    for col in clean_df.columns:
        series = clean_df[col]
        non_null = series.dropna().astype(str)
        whitespace_issues[col] = int((non_null != non_null.str.strip()).sum())
        clean_df[col] = series.apply(
            lambda x: x.strip() if isinstance(x, str) else x
        )

    missing_or_empty = {
        col: int(
            clean_df[col].isna().sum()
            + (clean_df[col].dropna().astype(str) == "").sum()
        )
        for col in clean_df.columns
    }

    exact_dup_rows = int(clean_df.duplicated().sum())
    dup_image_ids = clean_df[clean_df.duplicated(subset=["Image"], keep=False)]
    clean_df["expected_filename"] = (
        clean_df["Image"].astype(str) + "." + clean_df["Format"].astype(str).str.lower()
    )
    dup_filenames = clean_df[
        clean_df.duplicated(subset=["expected_filename"], keep=False)
    ]

    summary = {
        "missing_or_empty_by_column": missing_or_empty,
        "leading_trailing_whitespace_by_column": whitespace_issues,
        "exact_duplicate_rows": exact_dup_rows,
        "duplicate_image_ids_count": int(len(dup_image_ids)),
        "duplicate_image_ids": dup_image_ids.to_dict(orient="records"),
        "duplicate_expected_filenames_count": int(len(dup_filenames)),
        "unique_formats_in_excel": {
            str(k): int(v) for k, v in clean_df["Format"].value_counts(dropna=False).items()
        },
        "unique_statuses_in_excel": {
            str(k): int(v) for k, v in clean_df["Status"].value_counts(dropna=False).items()
        },
    }
    return clean_df, summary


def _sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def scan_dataset_images(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Scan the 7 class folders, verify readability, and collect image metadata."""
    records: list[dict[str, Any]] = []
    unexpected_root_dirs: list[str] = []
    expected_folder_names = set(FOLDER_TO_CLASS.keys())

    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and entry.name not in expected_folder_names and entry.name != OUTPUT_DIRNAME:
            unexpected_root_dirs.append(entry.name)

    for folder_name, folder_class in SEVEN_CLASS_FOLDERS:
        folder_path = root / folder_name
        if not folder_path.exists():
            continue

        for file_path in sorted(folder_path.iterdir(), key=lambda p: p.name):
            if not file_path.is_file():
                continue

            ext = file_path.suffix.lstrip(".").lower()
            size_bytes = file_path.stat().st_size
            sha256 = _sha256_file(file_path)

            width = height = None
            pil_format = pil_mode = exif_orientation = None
            is_valid_image = True
            error_msg = None

            try:
                with Image.open(file_path) as img:
                    img.verify()
                with Image.open(file_path) as img:
                    exif = img.getexif()
                    exif_orientation = int(exif.get(274)) if 274 in exif else None
                    oriented = ImageOps.exif_transpose(img)
                    width, height = oriented.size
                    pil_format = img.format
                    pil_mode = img.mode
            except Exception as exc:  # noqa: BLE001
                is_valid_image = False
                error_msg = str(exc)

            records.append(
                {
                    "folder_name": folder_name,
                    "folder_class": folder_class,
                    "filename": file_path.name,
                    "image_stem": file_path.stem,
                    "file_extension": ext,
                    "relative_path": file_path.relative_to(root).as_posix(),
                    "file_size_bytes": size_bytes,
                    "file_size_kb": round(size_bytes / 1024.0, 2),
                    "sha256": sha256,
                    "width": width,
                    "height": height,
                    "aspect_ratio": round(width / height, 4) if width and height else None,
                    "pil_format": pil_format,
                    "color_mode": pil_mode,
                    "exif_orientation": exif_orientation,
                    "is_valid_image": is_valid_image,
                    "error": error_msg,
                }
            )

    disk_df = pd.DataFrame(records)
    dup_disk_filenames = disk_df[disk_df.duplicated(subset=["filename"], keep=False)]
    dup_hashes = disk_df[disk_df.duplicated(subset=["sha256"], keep=False)]

    hash_groups: list[list[str]] = []
    if not dup_hashes.empty:
        for _, grp in dup_hashes.groupby("sha256"):
            hash_groups.append(grp["relative_path"].tolist())

    disk_summary = {
        "total_files_on_disk": int(len(disk_df)),
        "unexpected_root_directories": unexpected_root_dirs,
        "corrupted_or_unreadable_count": int((~disk_df["is_valid_image"]).sum()),
        "corrupted_files": disk_df.loc[~disk_df["is_valid_image"], ["relative_path", "error"]].to_dict(orient="records"),
        "duplicate_filenames_across_folders_count": int(len(dup_disk_filenames)),
        "duplicate_filenames_across_folders": dup_disk_filenames[["relative_path", "folder_class"]].to_dict(orient="records"),
        "exact_duplicate_image_content_groups_count": len(hash_groups),
        "exact_duplicate_image_content_groups": hash_groups,
    }
    return disk_df, disk_summary


def reconcile_annotations_and_files(
    excel_df: pd.DataFrame, disk_df: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cross-check Excel annotation records against files present on disk."""
    merged = pd.merge(
        disk_df,
        excel_df,
        left_on="filename",
        right_on="expected_filename",
        how="outer",
        indicator=True,
    )

    on_disk_only = merged[merged["_merge"] == "left_only"]
    in_excel_only = merged[merged["_merge"] == "right_only"]
    both = merged[merged["_merge"] == "both"].copy()

    both["status_matches_folder"] = both["folder_class"] == both["Status"]
    both["format_matches_extension"] = (
        both["file_extension"].str.lower() == both["Format"].astype(str).str.lower()
    )
    both["three_class"] = both["Status"].map(THREE_CLASS_MAPPING)

    status_mismatches = both[~both["status_matches_folder"]]
    format_mismatches = both[~both["format_matches_extension"]]
    unmapped_classes = both[both["three_class"].isna()]

    reconciliation = {
        "matched_records_count": int(len(both)),
        "files_on_disk_missing_from_excel_count": int(len(on_disk_only)),
        "files_on_disk_missing_from_excel": on_disk_only["relative_path"].dropna().tolist(),
        "excel_rows_missing_file_on_disk_count": int(len(in_excel_only)),
        "excel_rows_missing_file_on_disk": in_excel_only[["Image", "Format", "Status"]].to_dict(orient="records"),
        "status_vs_folder_mismatch_count": int(len(status_mismatches)),
        "status_vs_folder_mismatches": status_mismatches[["relative_path", "folder_class", "Status"]].to_dict(orient="records"),
        "format_vs_extension_mismatch_count": int(len(format_mismatches)),
        "format_vs_extension_mismatches": format_mismatches[["relative_path", "file_extension", "Format"]].to_dict(orient="records"),
        "unmapped_three_class_count": int(len(unmapped_classes)),
        "all_files_match_annotations": bool(
            len(on_disk_only) == 0
            and len(in_excel_only) == 0
            and len(status_mismatches) == 0
            and len(format_mismatches) == 0
        ),
    }
    return both, reconciliation


def summarize_dimensions_and_formats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary statistics for image dimensions, aspect ratios, formats, and sizes."""
    valid = df[df["is_valid_image"]].copy()
    valid["resolution"] = valid["width"].astype(int).astype(str) + "x" + valid["height"].astype(int).astype(str)

    per_class_dims: dict[str, Any] = {}
    for cls_name in SEVEN_CLASS_ORDER:
        sub = valid[valid["Status"] == cls_name]
        per_class_dims[cls_name] = {
            "count": int(len(sub)),
            "resolutions": {str(k): int(v) for k, v in sub["resolution"].value_counts().items()},
            "mean_size_kb": round(float(sub["file_size_kb"].mean()), 2) if len(sub) else None,
        }

    return {
        "valid_image_count": int(len(valid)),
        "pil_formats": {str(k): int(v) for k, v in valid["pil_format"].value_counts(dropna=False).items()},
        "file_extensions": {str(k): int(v) for k, v in valid["file_extension"].value_counts(dropna=False).items()},
        "color_modes": {str(k): int(v) for k, v in valid["color_mode"].value_counts(dropna=False).items()},
        "exif_orientations": {
            str(k): int(v) for k, v in valid["exif_orientation"].value_counts(dropna=False).items()
        },
        "unique_resolutions": {str(k): int(v) for k, v in valid["resolution"].value_counts().items()},
        "width_px": {
            "min": int(valid["width"].min()),
            "max": int(valid["width"].max()),
            "mean": round(float(valid["width"].mean()), 2),
            "median": float(valid["width"].median()),
        },
        "height_px": {
            "min": int(valid["height"].min()),
            "max": int(valid["height"].max()),
            "mean": round(float(valid["height"].mean()), 2),
            "median": float(valid["height"].median()),
        },
        "aspect_ratio": {
            "min": round(float(valid["aspect_ratio"].min()), 4),
            "max": round(float(valid["aspect_ratio"].max()), 4),
            "mean": round(float(valid["aspect_ratio"].mean()), 4),
        },
        "file_size_kb": {
            "total_mb": round(float(valid["file_size_bytes"].sum()) / (1024 * 1024), 2),
            "min": round(float(valid["file_size_kb"].min()), 2),
            "max": round(float(valid["file_size_kb"].max()), 2),
            "mean": round(float(valid["file_size_kb"].mean()), 2),
            "median": round(float(valid["file_size_kb"].median()), 2),
        },
        "per_class_summary": per_class_dims,
    }


def compute_distributions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute ordered 7-class and 3-class distribution tables."""
    total = len(df)

    seven_rows = []
    for folder_name, cls_name in SEVEN_CLASS_FOLDERS:
        count = int((df["Status"] == cls_name).sum())
        folder_count = int((df["folder_class"] == cls_name).sum())
        seven_rows.append(
            {
                "folder_name": folder_name,
                "seven_class": cls_name,
                "three_class": THREE_CLASS_MAPPING[cls_name],
                "excel_count": count,
                "folder_count": folder_count,
                "percentage": round((count / total) * 100.0, 2) if total else 0.0,
            }
        )
    seven_df = pd.DataFrame(seven_rows)

    three_rows = []
    for cls3 in THREE_CLASS_ORDER:
        sub = df[df["three_class"] == cls3]
        count = int(len(sub))
        subclasses = [k for k, v in THREE_CLASS_MAPPING.items() if v == cls3]
        three_rows.append(
            {
                "three_class": cls3,
                "included_seven_classes": ", ".join(subclasses),
                "count": count,
                "percentage": round((count / total) * 100.0, 2) if total else 0.0,
            }
        )
    three_df = pd.DataFrame(three_rows)
    return seven_df, three_df


def plot_seven_class_distribution(seven_df: pd.DataFrame, output_path: Path) -> None:
    """Save a horizontal and vertical overview chart of the 7-class distribution."""
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=180)
    palette = {
        "Healthy": "#2E8B57",
        "NPDR": "#E69F00",
        "PDR": "#C0392B",
    }
    colors = [palette[c] for c in seven_df["three_class"]]
    labels = seven_df["seven_class"].tolist()
    counts = seven_df["excel_count"].tolist()
    pcts = seven_df["percentage"].tolist()

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, counts, color=colors, edgecolor="#222222", linewidth=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Images", fontsize=11)
    ax.set_title(
        f"Seven-Class Diabetic Retinopathy Distribution (N = {sum(counts):,})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlim(0, max(counts) * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, count, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_width() + max(counts) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{count} ({pct:.2f}%)",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
        )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=palette[name], label=name)
        for name in THREE_CLASS_ORDER
    ]
    ax.legend(handles=handles, title="3-Class Group", loc="lower right", frameon=True)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_three_class_distribution(
    three_df: pd.DataFrame, seven_df: pd.DataFrame, output_path: Path
) -> None:
    """Save a two-panel chart of the 3-class distribution (Healthy, NPDR, PDR)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), dpi=180)
    palette = ["#2E8B57", "#E69F00", "#C0392B"]

    classes = three_df["three_class"].tolist()
    counts = three_df["count"].tolist()
    pcts = three_df["percentage"].tolist()

    bars = ax1.bar(classes, counts, color=palette, edgecolor="#222222", linewidth=0.7, width=0.55)
    ax1.set_ylabel("Number of Images", fontsize=11)
    ax1.set_title("Three-Class Distribution (Count & Share)", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, max(counts) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, count, pct in zip(bars, counts, pcts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.02,
            f"{count}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # Stacked composition by 7-class subtypes
    bottom = np.zeros(len(THREE_CLASS_ORDER))
    sub_palette = plt.cm.tab10(np.linspace(0, 0.85, len(SEVEN_CLASS_ORDER)))
    x = np.arange(len(THREE_CLASS_ORDER))
    for idx, (_, row) in enumerate(seven_df.iterrows()):
        cls3 = row["three_class"]
        cls3_idx = THREE_CLASS_ORDER.index(cls3)
        vals = np.zeros(len(THREE_CLASS_ORDER))
        vals[cls3_idx] = row["excel_count"]
        ax2.bar(
            x,
            vals,
            bottom=bottom,
            width=0.55,
            color=sub_palette[idx],
            edgecolor="#222222",
            linewidth=0.5,
            label=f"{row['seven_class']} ({row['excel_count']})",
        )
        bottom += vals

    ax2.set_xticks(x)
    ax2.set_xticklabels(THREE_CLASS_ORDER, fontsize=10.5)
    ax2.set_ylabel("Number of Images", fontsize=11)
    ax2.set_title("3-Class Composition by Original 7 Classes", fontsize=12, fontweight="bold")
    ax2.set_ylim(0, max(counts) * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8.3, loc="upper right", frameon=True)

    fig.suptitle(
        f"Diabetic Retinopathy 3-Class Mapping Summary (N = {sum(counts):,})",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_image_properties(df: pd.DataFrame, output_path: Path) -> None:
    """Save a summary plot of image resolutions and file size distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)
    valid = df[df["is_valid_image"]].copy()
    valid["resolution"] = valid["width"].astype(int).astype(str) + "x" + valid["height"].astype(int).astype(str)

    res_counts = valid["resolution"].value_counts()
    ax1.bar(res_counts.index, res_counts.values, color="#3B7EA1", edgecolor="#222222", width=0.5)
    ax1.set_title("Image Resolution Distribution", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Resolution (Width x Height px)", fontsize=10.5)
    ax1.set_ylabel("Number of Images", fontsize=10.5)
    ax1.set_ylim(0, max(res_counts.values) * 1.15)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for i, val in enumerate(res_counts.values):
        ax1.text(i, val + max(res_counts.values) * 0.02, str(val), ha="center", fontweight="bold")

    box_data = [
        valid.loc[valid["Status"] == cls_name, "file_size_kb"].values
        for cls_name in SEVEN_CLASS_ORDER
    ]
    ax2.boxplot(box_data, tick_labels=[f"C{i+1}" for i in range(len(SEVEN_CLASS_ORDER))], patch_artist=True)
    ax2.set_title("File Size Distribution Across 7 Classes", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Class (C1: No DR ... C7: Advanced PDR)", fontsize=10)
    ax2.set_ylabel("File Size (KB)", fontsize=10.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(
    summary: dict[str, Any],
    seven_df: pd.DataFrame,
    three_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Write a readable Markdown summary report of all EDA findings."""
    excel = summary["excel_inspection"]
    quality = summary["excel_quality"]
    disk = summary["disk_scan"]
    rec = summary["reconciliation"]
    dims = summary["dimensions_and_formats"]

    lines = [
        "# Diabetic Retinopathy Dataset — Initial EDA Report",
        "",
        "## 1. Excel Annotation File Inspection",
        f"- **File:** `{excel['file_name']}` ({excel['file_size_bytes']:,} bytes)",
        f"- **Sheets:** {', '.join(excel['sheet_names'])} (analyzed `{excel['active_sheet']}`)",
        f"- **Shape:** {excel['row_count']:,} rows × {excel['column_count']} columns",
        f"- **Columns:** {', '.join(f'`{c}`' for c in excel['columns'])}",
        f"- **Unique `Format` values:** {excel['unique_formats_in_excel'] if 'unique_formats_in_excel' in excel else quality['unique_formats_in_excel']}",
        "",
        "## 2. File-to-Annotation Reconciliation & Integrity",
        f"- **Total image files on disk:** {disk['total_files_on_disk']:,}",
        f"- **Matched records (disk ↔ Excel):** {rec['matched_records_count']:,}",
        f"- **All files match annotations:** `{rec['all_files_match_annotations']}`",
        f"- **Files on disk missing from Excel:** {rec['files_on_disk_missing_from_excel_count']}",
        f"- **Excel rows missing from disk:** {rec['excel_rows_missing_file_on_disk_count']}",
        f"- **Folder vs. Excel `Status` mismatches:** {rec['status_vs_folder_mismatch_count']}",
        f"- **Extension vs. Excel `Format` mismatches:** {rec['format_vs_extension_mismatch_count']}",
        f"- **Corrupted or unreadable images:** {disk['corrupted_or_unreadable_count']}",
        "",
        "## 3. Missing & Duplicate Records",
        f"- **Missing or empty values in Excel:** {quality['missing_or_empty_by_column']}",
        f"- **Leading/trailing whitespace issues:** {quality['leading_trailing_whitespace_by_column']}",
        f"- **Exact duplicate Excel rows:** {quality['exact_duplicate_rows']}",
        f"- **Duplicate `Image` IDs in Excel:** {quality['duplicate_image_ids_count']}",
        f"- **Duplicate filenames across folders:** {disk['duplicate_filenames_across_folders_count']}",
        f"- **Exact duplicate image content groups (SHA-256):** {disk['exact_duplicate_image_content_groups_count']}",
    ]

    if disk["exact_duplicate_image_content_groups"]:
        lines.append("- **Duplicate content groups:**")
        for grp in disk["exact_duplicate_image_content_groups"]:
            lines.append(f"  - {', '.join(f'`{p}`' for p in grp)}")

    lines.extend(
        [
            "",
            "## 4. Image Dimensions, Formats & File Sizes",
            f"- **PIL formats:** {dims['pil_formats']}",
            f"- **Color modes:** {dims['color_modes']}",
            f"- **Unique resolutions:** {dims['unique_resolutions']}",
            f"- **Width (px):** min={dims['width_px']['min']}, max={dims['width_px']['max']}, mean={dims['width_px']['mean']}, median={dims['width_px']['median']}",
            f"- **Height (px):** min={dims['height_px']['min']}, max={dims['height_px']['max']}, mean={dims['height_px']['mean']}, median={dims['height_px']['median']}",
            f"- **Aspect ratio:** min={dims['aspect_ratio']['min']}, max={dims['aspect_ratio']['max']}, mean={dims['aspect_ratio']['mean']}",
            f"- **Total dataset image size:** {dims['file_size_kb']['total_mb']} MB (mean {dims['file_size_kb']['mean']} KB/image, range {dims['file_size_kb']['min']}–{dims['file_size_kb']['max']} KB)",
            "",
            "## 5. Seven-Class Distribution",
            "",
            "| Folder | Class (`Status`) | 3-Class Group | Excel Count | Folder Count | Share (%) |",
            "| :--- | :--- | :--- | ---: | ---: | ---: |",
        ]
    )

    for _, r in seven_df.iterrows():
        lines.append(
            f"| `{r['folder_name']}` | {r['seven_class']} | {r['three_class']} | {r['excel_count']} | {r['folder_count']} | {r['percentage']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 6. Three-Class Mapping (`Healthy`, `NPDR`, `PDR`)",
            "",
            "| Three-Class Label | Included Original Classes | Image Count | Share (%) |",
            "| :--- | :--- | ---: | ---: |",
        ]
    )

    for _, r in three_df.iterrows():
        lines.append(
            f"| **{r['three_class']}** | {r['included_seven_classes']} | {r['count']} | {r['percentage']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 7. Generated Artifacts",
            "- `eda_outputs/seven_class_distribution.png`",
            "- `eda_outputs/three_class_distribution.png`",
            "- `eda_outputs/image_properties.png`",
            "- `eda_outputs/dataset_metadata.csv`",
            "- `eda_outputs/class_distribution_7class.csv`",
            "- `eda_outputs/class_distribution_3class.csv`",
            "- `eda_outputs/eda_summary.json`",
        ]
    )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run the full read-only EDA pipeline and save outputs under ``eda_outputs/``."""
    project_root = Path(__file__).resolve().parent
    excel_path = project_root / EXCEL_FILENAME
    output_dir = project_root / OUTPUT_DIRNAME
    output_dir.mkdir(exist_ok=True)

    raw_excel_df, excel_meta = load_excel_annotations(excel_path)
    excel_df, excel_quality = inspect_excel_quality(raw_excel_df)
    disk_df, disk_summary = scan_dataset_images(project_root)
    merged_df, reconciliation = reconcile_annotations_and_files(excel_df, disk_df)
    dims_summary = summarize_dimensions_and_formats(merged_df)
    seven_df, three_df = compute_distributions(merged_df)

    # Save tabular outputs
    export_cols = [
        "Image",
        "filename",
        "relative_path",
        "folder_name",
        "folder_class",
        "Status",
        "three_class",
        "Format",
        "file_extension",
        "pil_format",
        "color_mode",
        "width",
        "height",
        "aspect_ratio",
        "exif_orientation",
        "file_size_bytes",
        "file_size_kb",
        "is_valid_image",
        "status_matches_folder",
        "format_matches_extension",
        "sha256",
    ]
    merged_df[export_cols].to_csv(output_dir / "dataset_metadata.csv", index=False)
    seven_df.to_csv(output_dir / "class_distribution_7class.csv", index=False)
    three_df.to_csv(output_dir / "class_distribution_3class.csv", index=False)

    # Generate charts
    plot_seven_class_distribution(seven_df, output_dir / "seven_class_distribution.png")
    plot_three_class_distribution(three_df, seven_df, output_dir / "three_class_distribution.png")
    plot_image_properties(merged_df, output_dir / "image_properties.png")

    summary = {
        "excel_inspection": excel_meta,
        "excel_quality": excel_quality,
        "disk_scan": disk_summary,
        "reconciliation": reconciliation,
        "dimensions_and_formats": dims_summary,
        "seven_class_distribution": seven_df.to_dict(orient="records"),
        "three_class_distribution": three_df.to_dict(orient="records"),
    }
    (output_dir / "eda_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_markdown_report(summary, seven_df, three_df, output_dir / "eda_report.md")

    print("EDA complete. Outputs written to:", output_dir)
    print(json.dumps(
        {
            "excel_rows": excel_meta["row_count"],
            "disk_files": disk_summary["total_files_on_disk"],
            "all_files_match_annotations": reconciliation["all_files_match_annotations"],
            "corrupted_images": disk_summary["corrupted_or_unreadable_count"],
            "duplicate_image_content_groups": disk_summary["exact_duplicate_image_content_groups_count"],
            "unique_resolutions": dims_summary["unique_resolutions"],
            "three_class_counts": {
                r["three_class"]: r["count"] for r in three_df.to_dict(orient="records")
            },
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
