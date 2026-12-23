# Concepts

This page is the theory behind the code. Each section names the file that implements it.

## 1. Grayscale and histograms

**Files:** `utils/images.py`, `analyzers/brightness.py`

A color image has three channels. Most of these checks only need **brightness**, so the pipeline converts to grayscale (one number per pixel, 0–255).

A **histogram** counts how many pixels have each intensity:

```
count
  |     dark photo          well-lit photo         overexposed photo
  |     ##                  .  ##  .                    ##
  |     ####                ########                    ####
  |     ######              ##########                  ######
  +-----0------128------255  0------128------255  0------128------255
```

- Dark image: mass on the left.
- Overexposed image: mass on the right, often a spike at 255 (clipped highlights).

`histogram()` in `brightness.py` returns a normalized histogram that sums to 1. The tests use it so you can see the idea even though the pass/fail rules use ratios, which are cheaper.

## 2. Darkness

**File:** `analyzers/brightness.py`

Two numbers:

| Metric | Meaning |
|---|---|
| `mean_brightness` | average gray value |
| `dark_pixel_ratio` | fraction of pixels `< dark_pixel_value` (default 40) |

The image is dark if **either** number crosses its threshold. Mean catches a globally dim frame. The ratio catches a mostly black frame with a small bright sticker.

## 3. Overexposure

**File:** `analyzers/exposure.py`

`bright_pixel_ratio` is the fraction of pixels `>= 245`.

The rule also requires `mean_brightness >= 220`. A night photo with one street lamp can have a few saturated pixels without being overexposed overall.

## 4. Blur and the Laplacian

**File:** `analyzers/blur.py`

The Laplacian kernel is a discrete second derivative:

```
 0  1  0
 1 -4  1
 0  1  0
```

On a flat region the response is near 0. On a sharp edge it is large (positive or negative). **Variance** of that response is the sharpness score:

- high variance → many strong edges → sharp
- low variance → smeared edges → blurry

Implementation notes worth saying in an interview:

- `cv2.Laplacian(..., cv2.CV_64F)` keeps negative values. If you stay in `uint8`, negatives clip to 0 and the variance is wrong.
- Images wider than 640 px are resized first (`resize_width`). Laplacian variance grows with resolution, so a fixed threshold would otherwise treat a 4K sharp photo and a 640 px sharp photo differently.
- A sharp photo of a blank wall still has low variance. No-reference blur metrics have this failure mode.
- Dark and overexposed frames also lose contrast, so Laplacian variance drops even when the camera was in focus. The scorer records the variance but does not add `BLURRY` when `DARK` or `OVEREXPOSED` already fired.

## 5. Perceptual hashing

**File:** `analyzers/duplicates.py`

Training sets often contain burst shots, re-saved JPEGs, and resized copies. Exact file hashes miss those.

**pHash** keeps the coarse structure:

1. Resize to 32×32 grayscale.
2. 2D DCT (`cv2.dct`). Low frequencies move to the top-left.
3. Keep the 8×8 low-frequency block.
4. Median of those values (skipping the DC / brightness term).
5. Bit = 1 if the value is above the median.
6. 64 bits → 16 hex characters.

**Hamming distance** = number of bits that differ. Default: distance `<= 6` means near-duplicate.

Union-find groups chains: if A matches B and B matches C, all three are one cluster. The pipeline keeps the cluster member with the best quality score.

## 6. Combined quality score

**File:** `analyzers/scorer.py`

Hard rules catch obvious failures. The score ranks the rest:

```
score = 0.25*brightness + 0.35*blur + 0.25*exposure + 0.15*resolution
```

Each part is scaled to 0–100. Blur has the largest weight because a smeared label is usually worse for OCR / detection than a slightly dim frame.

If the score is below `min_score` (default 55), the image gets `LOW_QUALITY` even when no single hard rule fired.

## 7. Pillow vs OpenCV

**File:** `utils/images.py`

| Library | Channel order | Used for |
|---|---|---|
| Pillow | RGB | reading many file formats reliably |
| OpenCV | BGR | Laplacian, resize, DCT, color convert |

The loader converts once. If you skip that conversion, red and blue swap. Brightness would still look almost right (grayscale mix changes), which makes the bug easy to miss.

## 8. What this is not

- Not a full-reference metric (no "perfect" original image is required).
- Not BRISQUE / NIQE / a CNN IQA model.
- Not aesthetic scoring ("is this a nice photo?").
- Not object detection. It never looks for products or labels.

Those distinctions matter when someone asks "why didn't you use a neural network?" A fair answer: classical metrics are fast, explainable, and enough for a first training-data gate. A learned model can come later if these rules miss too many cases.
