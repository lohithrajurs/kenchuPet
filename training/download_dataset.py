"""Download free public datasets for PawLife model training.

Datasets downloaded automatically (no account needed):
  - Oxford-IIIT Pet Dataset  (~800 MB)  → normal_appearance class
    URL: https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz
    Licence: Creative Commons Attribution-ShareAlike 4.0

Datasets downloaded via Kaggle API (optional — needs ~/.kaggle/kaggle.json):
  - nafisur5/dog-skin-disease-dataset  → skin_irritation, wound_lesion, normal_appearance

Usage:
    python training/download_dataset.py

    # With Kaggle credentials for condition-class images:
    set KAGGLE_USERNAME=your_username    # Windows
    set KAGGLE_KEY=your_api_key
    python training/download_dataset.py

    # Then:
    python training/build_manifest.py training/data/raw_images
    python training/prepare_dataset.py training/data/manifest.csv
    python training/train.py training/data/split.csv --epochs 20
    python training/export_onnx.py
"""
import os, sys, tarfile, zipfile
from pathlib import Path
from urllib.request import urlretrieve

HERE = Path(__file__).parent
DATA_DIR = HERE / "data" / "raw_images"

# ---------------------------------------------------------------------------
# Oxford-IIIT Pet Dataset
# ---------------------------------------------------------------------------
OXFORD_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"
OXFORD_TAR = HERE / "data" / "_oxford_pet_images.tar.gz"
OXFORD_OUT = DATA_DIR / "normal_appearance"

# ---------------------------------------------------------------------------
# Kaggle Dog Skin Disease dataset
# ---------------------------------------------------------------------------
KAGGLE_DATASET = "nafisur5/dog-skin-disease-dataset"
KAGGLE_ZIP = HERE / "data" / "_dog_skin_disease.zip"
# Map Kaggle class folder names → our class names. Update if the dataset changes.
KAGGLE_CLASS_MAP = {
    "Healthy":        "normal_appearance",
    "Bacterial Dermatosis": "skin_irritation",
    "Fungal Infections": "skin_irritation",
    "Hypersensitivity Allergic Dermatosis": "skin_irritation",
    "Mange":          "skin_irritation",
    "Ringworm":       "skin_irritation",
    "Wounds":         "wound_lesion",
}


def _progress(block_num, block_size, total_size):
    if total_size > 0:
        pct = min(100, block_num * block_size * 100 // total_size)
        print(f"\r  {pct}% downloaded", end="", flush=True)


def download_oxford():
    """Download and extract Oxford-IIIT Pet images into normal_appearance/."""
    print("\n=== Oxford-IIIT Pet Dataset (normal_appearance class) ===")
    OXFORD_OUT.mkdir(parents=True, exist_ok=True)

    existing = list(OXFORD_OUT.glob("*.jpg")) + list(OXFORD_OUT.glob("*.png"))
    if len(existing) >= 100:
        print(f"  Already downloaded: {len(existing)} images in {OXFORD_OUT}")
        return

    if not OXFORD_TAR.exists():
        print(f"  Downloading from {OXFORD_URL} ...")
        OXFORD_TAR.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(OXFORD_URL, OXFORD_TAR, _progress)
        print()
    else:
        print(f"  Archive already present: {OXFORD_TAR}")

    print("  Extracting images...")
    extracted = 0
    with tarfile.open(OXFORD_TAR, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            suffix = Path(member.name).suffix.lower()
            if suffix not in {".jpg", ".jpeg", ".png"}:
                continue
            member.name = Path(member.name).name  # strip path, flatten into one dir
            tar.extract(member, OXFORD_OUT)
            extracted += 1
    print(f"  Extracted {extracted} images → {OXFORD_OUT}")
    print(
        "\n  IMPORTANT: Oxford-IIIT Pet images show HEALTHY pets (all breeds).\n"
        "  They are ideal for the normal_appearance class.\n"
        "  Licence: Creative Commons Attribution-ShareAlike 4.0\n"
        "  Citation: Parkhi et al. (2012) 'Cats and Dogs', CVPR."
    )


def download_kaggle():
    """Download and extract Kaggle Dog Skin Disease dataset if credentials are present."""
    username = os.environ.get("KAGGLE_USERNAME", "")
    key = os.environ.get("KAGGLE_KEY", "")
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"

    if not (username and key) and not kaggle_json.exists():
        print(
            "\n=== Kaggle Dog Skin Disease Dataset (skipped) ===\n"
            "  To download condition-class images automatically, set:\n"
            "    Windows:    set KAGGLE_USERNAME=... && set KAGGLE_KEY=...\n"
            "    Mac/Linux:  export KAGGLE_USERNAME=... KAGGLE_KEY=...\n"
            "  Or place your ~/.kaggle/kaggle.json file.\n"
            "  Then re-run this script.\n"
            "\n"
            "  Alternatively, download manually:\n"
            "    https://www.kaggle.com/datasets/nafisur5/dog-skin-disease-dataset\n"
            "  and extract into training/data/raw_images/<class_name>/ folders.\n"
            "  Valid class names: skin_irritation  wound_lesion  eye_abnormality  ear_abnormality"
        )
        return

    print(f"\n=== Kaggle: {KAGGLE_DATASET} ===")
    try:
        import kaggle  # pip install kaggle
    except ImportError:
        print("  Installing Kaggle API...")
        os.system(f"{sys.executable} -m pip install -q kaggle")
        import kaggle

    if not KAGGLE_ZIP.exists():
        print(f"  Downloading dataset '{KAGGLE_DATASET}'...")
        KAGGLE_ZIP.parent.mkdir(parents=True, exist_ok=True)
        import kaggle.api
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(KAGGLE_DATASET, path=str(KAGGLE_ZIP.parent), unzip=False)
    else:
        print(f"  Archive already present: {KAGGLE_ZIP}")

    print("  Extracting and mapping to PawLife class folders...")
    mapped = 0
    with zipfile.ZipFile(KAGGLE_ZIP, "r") as zf:
        for name in zf.namelist():
            p = Path(name)
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            # Try to match a parent folder to our class map.
            our_class = None
            for part in p.parts:
                our_class = KAGGLE_CLASS_MAP.get(part)
                if our_class:
                    break
            if not our_class:
                continue
            dest_dir = DATA_DIR / our_class
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / p.name
            if not dest.exists():
                dest.write_bytes(zf.read(name))
                mapped += 1
    print(f"  Mapped {mapped} images → {DATA_DIR}")


def print_summary():
    print("\n=== Dataset summary ===")
    total = 0
    for class_dir in sorted(DATA_DIR.iterdir()):
        if not class_dir.is_dir():
            continue
        imgs = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.jpeg")) + \
               list(class_dir.glob("*.png")) + list(class_dir.glob("*.webp"))
        flag = "" if len(imgs) >= 100 else "  <-- fewer than 100 (need more data)"
        print(f"  {class_dir.name:28} {len(imgs):6} images{flag}")
        total += len(imgs)
    print(f"\n  Total: {total} images")

    if total > 0:
        print(
            "\nNext steps:\n"
            "  python training/build_manifest.py training/data/raw_images\n"
            "  python training/prepare_dataset.py training/data/manifest.csv\n"
            "  python training/train.py training/data/split.csv --epochs 20\n"
            "  python training/export_onnx.py\n"
            "\nOr just run:  training\\auto_train.bat  (Windows)\n"
            "         or:  bash training/auto_train.sh  (Mac/Linux)"
        )
    else:
        print(
            "\n  No images downloaded yet.\n"
            "  For condition classes (skin_irritation, wound_lesion, eye_abnormality, ear_abnormality),\n"
            "  add your own images in folders under training/data/raw_images/<class_name>/\n"
            "  At least 100 images per class are needed."
        )


if __name__ == "__main__":
    print("PawLife training dataset downloader")
    print("====================================")
    download_oxford()
    download_kaggle()
    print_summary()
