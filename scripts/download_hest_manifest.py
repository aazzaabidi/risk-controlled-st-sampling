"""Selectively download ONLY the slides listed in a manifest from MahmoodLab/hest on Hugging Face.

Prerequisites:
  1. Accept the gated dataset terms at https://huggingface.co/datasets/MahmoodLab/hest
  2. Install huggingface_hub: pip install huggingface_hub
  3. Authenticate: huggingface-cli login (or set HF_TOKEN env var)

Component presets (--components):
  - st_only : metadata/{id}.json + st/{id}.h5ad + tissue_seg/{id}*
              (Fast & tiny! Enough to run real-data geometry, archetype, & oracle audits.)
  - patches : st_only + patches/{id}.h5
              (Adds pre-aligned H&E patches ready for foundation-model feature extraction.)
  - full    : patches + wsis/{id}.tif
              (Adds full pyramidal WSIs for custom tiling & full-tissue extrapolation.)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def build_allow_patterns(sample_ids: list[str], components: str) -> list[str]:
    patterns: list[str] = []
    for sid in sample_ids:
        patterns.append(f"metadata/{sid}.json")
        patterns.append(f"st/{sid}.h5ad")
        patterns.append(f"tissue_seg/{sid}*")
        if components in ("patches", "full"):
            patterns.append(f"patches/{sid}.h5")
        if components == "full":
            patterns.append(f"wsis/{sid}.tif")
    return patterns


def main() -> None:
    parser = argparse.ArgumentParser(description="Selectively download HEST-1k slides from a cohort manifest.")
    parser.add_argument("--manifest", required=True, help="Path to cohort manifest CSV (e.g. manifests/kidney_ccrcc_visium.csv).")
    parser.add_argument("--local-dir", default="data/hest_subset", help="Destination directory for downloaded HEST files.")
    parser.add_argument(
        "--components",
        choices=("st_only", "patches", "full"),
        default="st_only",
        help="Which HEST file layers to download (default: st_only for quick Phase 0 audit).",
    )
    parser.add_argument("--max-slides", type=int, default=None, help="Optional cap on number of slides (for quick smoke test).")
    parser.add_argument("--dry-run", action="store_true", help="Print patterns without downloading.")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if args.max_slides is not None:
        rows = rows[: args.max_slides]

    sample_ids = [r["id"].strip() for r in rows if r.get("id", "").strip()]
    unique_patients = sorted({r["canonical_patient_id"] for r in rows if r.get("canonical_patient_id")})
    patterns = build_allow_patterns(sample_ids, args.components)

    print(f"Manifest: {manifest_path}")
    print(f"Slides selected: {len(sample_ids)} | Unique patients: {len(unique_patients)} | Components: {args.components}")
    print(f"Total allow_patterns: {len(patterns)}")

    if args.dry_run:
        print("\n[DRY RUN] First 12 allow_patterns:")
        for p in patterns[:12]:
            print(f"  - {p}")
        return

    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to download from MahmoodLab/hest. Install via: pip install huggingface_hub"
        ) from exc

    dest = Path(args.local_dir)
    dest.mkdir(parents=True, exist_ok=True)
    print(f"\nDownloading from MahmoodLab/hest into {dest.resolve()} ...")
    snapshot_download(
        repo_id="MahmoodLab/hest",
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=str(dest),
    )
    print("Download complete.")


if __name__ == "__main__":
    main()
