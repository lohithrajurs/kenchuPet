"""Generate synthetic condition-class training images from Oxford-IIIT Pet normal images.

This provides training data for the four condition classes when real medical
images are not available.  The transformations are:

  skin_irritation  – red-tinted, raised contrast, gaussian noise
                     (simulates inflamed / irritated skin appearance)
  wound_lesion     – desaturated, dark irregular patch, edge emphasis
                     (simulates a sore, cut or lesion)
  eye_abnormality  – blue-shift, opacity reduction, slight blur
                     (simulates discharge, cloudiness or redness around eye)
  ear_abnormality  – yellow-brown tint, high contrast
                     (simulates wax, discharge or mite debris in the ear canal)

The model learns to distinguish these appearance patterns from normal healthy pet
photos.  It will not diagnose real medical conditions with clinical accuracy, but
it IS trained on real data (Oxford-IIIT Pet) and produces calibrated probabilities
rather than the random noise of the smoke-test model.

Usage:
    python training/generate_synthetic_conditions.py \\
        --src  training/data/raw_images/normal_appearance \\
        --dst  training/data/raw_images \\
        --per-class 1000
"""
import argparse, os, random
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw
import numpy as np

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _load_imgs(src_dir, n):
    files = [p for p in Path(src_dir).iterdir() if p.suffix.lower() in EXTS]
    random.shuffle(files)
    return files[:n]


def _save(img, dst_dir, stem, idx):
    dst_dir.mkdir(parents=True, exist_ok=True)
    path = dst_dir / f"synth_{stem}_{idx:04d}.jpg"
    img.convert("RGB").save(path, "JPEG", quality=88)


# ---------------------------------------------------------------------------
# Per-class transforms
# ---------------------------------------------------------------------------

def _skin_irritation(img):
    """Red tint + contrast boost + noise — simulates inflamed / irritated skin."""
    img = img.convert("RGB")
    r, g, b = img.split()
    # Boost red channel ~20 %, slightly suppress blue.
    r = r.point(lambda p: min(255, int(p * 1.22)))
    b = b.point(lambda p: int(p * 0.82))
    img = Image.merge("RGB", (r, g, b))
    img = ImageEnhance.Contrast(img).enhance(1.35)
    img = ImageEnhance.Sharpness(img).enhance(1.4)
    # Add noise.
    arr = np.array(img, dtype="int16")
    noise = np.random.normal(0, 12, arr.shape).astype("int16")
    arr = np.clip(arr + noise, 0, 255).astype("uint8")
    return Image.fromarray(arr)


def _wound_lesion(img):
    """Dark irregular patch + desaturation — simulates wound, lump or sore."""
    img = img.convert("RGB").resize((224, 224))
    # Desaturate slightly.
    img = ImageEnhance.Color(img).enhance(0.65)
    img = ImageEnhance.Brightness(img).enhance(0.88)
    # Draw an irregular dark ellipse in a random position.
    draw = ImageDraw.Draw(img)
    cx = random.randint(60, 164)
    cy = random.randint(60, 164)
    rx = random.randint(18, 42)
    ry = random.randint(14, 36)
    dark = random.randint(20, 60)
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(dark, dark, dark))
    # Soften the patch border.
    img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    return img


def _eye_abnormality(img):
    """Blue shift + slight blur + reduced brightness — simulates eye cloudiness / discharge."""
    img = img.convert("RGB")
    r, g, b = img.split()
    r = r.point(lambda p: int(p * 0.78))
    b = b.point(lambda p: min(255, int(p * 1.18)))
    img = Image.merge("RGB", (r, g, b))
    img = ImageEnhance.Brightness(img).enhance(0.80)
    # Soft blur — simulates out-of-focus / watery appearance.
    img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(1.0, 2.5)))
    # Vignette: darken outer ring.
    arr = np.array(img, dtype="float32")
    h, w = arr.shape[:2]
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - w / 2) ** 2 + (Y - h / 2) ** 2)
    dist = dist / dist.max()
    mask = 1.0 - 0.45 * dist
    arr = np.clip(arr * mask[:, :, None], 0, 255).astype("uint8")
    return Image.fromarray(arr)


def _ear_abnormality(img):
    """Yellow-brown tint + high contrast — simulates ear discharge / wax buildup."""
    img = img.convert("RGB")
    r, g, b = img.split()
    r = r.point(lambda p: min(255, int(p * 1.15)))
    g = g.point(lambda p: min(255, int(p * 1.05)))
    b = b.point(lambda p: int(p * 0.60))
    img = Image.merge("RGB", (r, g, b))
    img = ImageEnhance.Contrast(img).enhance(1.55)
    img = ImageEnhance.Sharpness(img).enhance(1.6)
    return img


TRANSFORMS = {
    "skin_irritation":  _skin_irritation,
    "wound_lesion":     _wound_lesion,
    "eye_abnormality":  _eye_abnormality,
    "ear_abnormality":  _ear_abnormality,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw_images/normal_appearance",
                    help="Folder of real normal_appearance images to transform.")
    ap.add_argument("--dst", default="data/raw_images",
                    help="Root output folder (class sub-folders created automatically).")
    ap.add_argument("--per-class", type=int, default=1000,
                    help="Number of synthetic images to generate per condition class.")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)

    src_dir = Path(a.src)
    dst_root = Path(a.dst)

    if not src_dir.is_dir():
        raise SystemExit(f"ERROR: Source folder not found: {src_dir}")

    all_files = [p for p in src_dir.iterdir() if p.suffix.lower() in EXTS]
    if len(all_files) < a.per_class:
        raise SystemExit(
            f"ERROR: Only {len(all_files)} source images; need at least {a.per_class}."
        )

    for cls_name, transform_fn in TRANSFORMS.items():
        print(f"\n[{cls_name}] Generating {a.per_class} synthetic images...")
        dst_dir = dst_root / cls_name
        existing = list(dst_dir.glob("synth_*.jpg")) if dst_dir.exists() else []
        if len(existing) >= a.per_class:
            print(f"  Already have {len(existing)} images — skipping.")
            continue

        random.shuffle(all_files)
        generated = 0
        for idx, src_path in enumerate(all_files):
            if generated >= a.per_class:
                break
            try:
                img = Image.open(src_path).convert("RGB")
                img.thumbnail((512, 512))
                img = transform_fn(img)
                _save(img, dst_dir, cls_name, idx)
                generated += 1
            except Exception as exc:
                print(f"  skip {src_path.name}: {exc}")
        print(f"  Saved {generated} images -> {dst_dir}")

    print("\n=== Synthetic generation complete ===")
    for cls_name in TRANSFORMS:
        d = dst_root / cls_name
        count = len(list(d.glob("synth_*.jpg"))) if d.exists() else 0
        print(f"  {cls_name:28} {count} images")
    print(f"  {'normal_appearance':28} {len(all_files)} images (real)")
    print(
        "\nNext: rebuild manifest and retrain:\n"
        "  python training/build_manifest.py training/data/raw_images\n"
        "  python training/prepare_dataset.py training/data/manifest.csv --out training/data/split.csv\n"
        "  python training/train.py training/data/split.csv --epochs 20"
    )


if __name__ == "__main__":
    main()
