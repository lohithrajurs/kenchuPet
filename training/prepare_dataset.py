"""Phase 4: validate the dataset manifest and make a leakage-safe train/val/test split.

Manifest CSV columns: image_path,species,label,source,license,review_status[,animal_id]
Use `animal_id` when several photos show the same animal, so they never straddle splits.
Usage: python training/prepare_dataset.py training/data/manifest.csv --min-per-class 100
"""
import argparse, csv, hashlib, random, sys
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED = ["image_path", "species", "label", "source", "license", "review_status"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("--min-per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    # Default: place split.csv alongside the manifest (avoids path-nesting when run from subdirs)
    ap.add_argument("--out", default=None, help="Output path for split.csv. Defaults to <manifest_dir>/split.csv")
    a = ap.parse_args()
    # Resolve output path: default to <manifest_dir>/split.csv so it's always next to the manifest.
    if a.out is None:
        a.out = str(Path(a.manifest).parent / "split.csv")

    root = Path(a.manifest).parent
    rows = list(csv.DictReader(open(a.manifest, newline="", encoding="utf-8")))
    missing = [c for c in REQUIRED if rows and c not in rows[0]]
    if missing: sys.exit(f"Manifest is missing columns: {missing}")

    seen, clean = {}, []
    for r in rows:
        p = root / r["image_path"]
        if not p.is_file(): print("skip (missing file):", r["image_path"]); continue
        if not r["license"].strip() or r["review_status"].strip().lower() != "reviewed":
            print("skip (no license / not reviewed):", r["image_path"]); continue
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen: print("skip (exact duplicate of", seen[h], "):", r["image_path"]); continue
        seen[h] = r["image_path"]; clean.append(r)

    counts = Counter(r["label"] for r in clean)
    keep = {k for k, v in counts.items() if v >= a.min_per_class}
    for k in sorted(set(counts) - keep): print(f"DROPPING class '{k}': only {counts[k]} images (< {a.min_per_class})")
    clean = [r for r in clean if r["label"] in keep]

    groups = defaultdict(list)                       # group = animal, else the image itself
    for r in clean: groups[r.get("animal_id") or r["image_path"]].append(r)
    keys = sorted(groups); random.Random(a.seed).shuffle(keys)
    n = len(keys); cut1, cut2 = int(n * .70), int(n * .85)
    for i, k in enumerate(keys):
        for r in groups[k]: r["split"] = "train" if i < cut1 else "val" if i < cut2 else "test"

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fields = list(clean[0].keys())
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(clean)
    print("\nClass x split counts (put this table in your report):")
    for lab in sorted(keep):
        print(f"  {lab:24}", {s: sum(1 for r in clean if r['label'] == lab and r['split'] == s) for s in ("train", "val", "test")})
    for lab in sorted(keep):
        for sp in ("train", "val", "test"):
            if not any(r["label"] == lab and r["split"] == sp for r in clean):
                print(f"WARNING: class '{lab}' has no images in {sp}. Collect more data or group fewer images per animal.")
    print("By species:", dict(Counter(r["species"] for r in clean)))


if __name__ == "__main__":
    main()
