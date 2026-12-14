"""Build a training manifest CSV from a folder tree where each sub-folder is a class label.

Expected input layout:
    <root>/
        normal_appearance/
            img001.jpg
            img002.jpg
        skin_irritation/
            img003.jpg
        wound_lesion/
            ...

Usage:
    python training/build_manifest.py training/data/raw_images \\
        --species dog --out training/data/manifest.csv

Required columns produced:
    image_path, species, label, source, license, review_status

Optional:
    animal_id  – set via --animal-id-prefix so images from the same animal
                 (e.g. a Kaggle sequence like dog_42_01.jpg, dog_42_02.jpg)
                 share one ID and are never split across train/val/test.
"""
import argparse, csv, os, sys
from pathlib import Path

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VALID_CLASSES = {"normal_appearance", "skin_irritation", "wound_lesion", "eye_abnormality", "ear_abnormality"}


def main():
    ap = argparse.ArgumentParser(description="Build manifest CSV from a class-per-subfolder image tree.")
    ap.add_argument("root", help="Root folder whose immediate sub-folders are class labels.")
    ap.add_argument("--species", default="dog", choices=["dog", "cat", "mixed"],
                    help="Species tag written to every row (use 'mixed' if the folder contains both).")
    ap.add_argument("--source", default="user-supplied",
                    help="Source / dataset name to record in the manifest.")
    ap.add_argument("--license", default="CC-BY-4.0",
                    help="License string to record in the manifest.")
    ap.add_argument("--out", default="training/data/manifest.csv",
                    help="Output path for the manifest CSV.")
    ap.add_argument("--animal-id-prefix", default="",
                    help="If set, the first part of the filename before the first '_' is used as "
                         "animal_id (after prepending this prefix). Prevents the same animal "
                         "appearing in both train and val/test splits.")
    a = ap.parse_args()

    root = Path(a.root)
    if not root.is_dir():
        sys.exit(f"ERROR: '{root}' is not a directory.")

    rows = []
    class_counts = {}

    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name
        if label not in VALID_CLASSES:
            print(f"  SKIP folder '{label}' — not a recognised class name.")
            print(f"       Valid classes: {', '.join(sorted(VALID_CLASSES))}")
            continue

        count = 0
        for img_file in sorted(class_dir.iterdir()):
            if img_file.suffix.lower() not in ALLOWED_EXTS:
                continue
            # Build a path relative to the manifest's output directory so the manifest
            # is portable (works regardless of where you clone the repo).
            rel = str(img_file.relative_to(root.parent)).replace("\\", "/")

            # Optionally derive animal_id from filename prefix.
            animal_id = ""
            if a.animal_id_prefix:
                stem = img_file.stem
                prefix_part = stem.split("_")[0] if "_" in stem else stem
                animal_id = a.animal_id_prefix + prefix_part

            rows.append({
                "image_path": rel,
                "species": a.species,
                "label": label,
                "source": a.source,
                "license": a.license,
                "review_status": "reviewed",
                "animal_id": animal_id,
            })
            count += 1
        class_counts[label] = count

    if not rows:
        sys.exit(
            "ERROR: No images found. Check that the root folder has sub-folders named after the "
            f"valid classes: {', '.join(sorted(VALID_CLASSES))}"
        )

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image_path", "species", "label", "source", "license", "review_status", "animal_id"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"\nManifest written to: {out_path}")
    print(f"Total images: {len(rows)}")
    print("\nPer-class counts:")
    for label in sorted(class_counts):
        count = class_counts[label]
        flag = "  OK" if count >= 100 else "  WARNING: fewer than 100 images — model may not learn this class well"
        print(f"  {label:24}  {count:5}{flag}")

    print(
        "\nNext step:\n"
        f"  python training/prepare_dataset.py {out_path} --min-per-class 100\n"
        "This will split the manifest into train / val / test sets."
    )


if __name__ == "__main__":
    main()
