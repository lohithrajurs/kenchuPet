# Sample test images for PawLife image screening

Upload these at `http://127.0.0.1:5000/ai/image-screening` to test the full pipeline.

**How to use each image:**
1. Go to `/ai/image-screening`
2. Select **Dog** as species
3. Tick the consent checkbox
4. Click **Choose file** → pick one of the images below
5. Click **Analyse photo**

---

| File | Quality gate | Expected result | Why |
|------|-------------|-----------------|-----|
| `1_normal_skin.jpg` | PASS | **Uncertain** | Smoke-test model has random weights — score ~0.49, below 0.60 threshold |
| `2_reddish_irritation.jpg` | PASS | **Uncertain** | Same reason — score ~0.48. A trained model would flag skin irritation |
| `3_eye_area.jpg` | PASS | **Completed** (with category) | Random weights happen to score ~0.68 (above threshold) |
| `4_too_dark_REJECTED.jpg` | REJECTED – too dark | **Unable to assess** | Mean brightness = 18, threshold < 45. Model never runs |
| `5_blurry_REJECTED.png` | REJECTED – blurry | **Unable to assess** | Edge variance = 268, threshold < 300. Model never runs. PNG format used to avoid JPEG block artifacts |

> These are synthetically generated images for pipeline testing only.
> They are **not** real pet photos and do not represent actual health conditions.
> Once you train a real model (see `training/README.md`), images 1 and 2 would
> return accurate predictions instead of "uncertain".
