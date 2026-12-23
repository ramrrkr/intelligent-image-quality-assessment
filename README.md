# Intelligent Image Quality Assessment

Screen images **before** they go into a model-training set. The tool flags:

- dark / underexposed photos
- blurry photos
- overexposed photos
- near-duplicate photos
- tiny or otherwise low-quality photos

This is a learning project. The code is split so you can read one idea at a time, then explain it in an interview.

## Why this exists

A vision model trained on bad images learns the wrong thing: motion blur becomes "normal", night shots hide labels, and 20 copies of the same frame overweight one example. Catching those files up front is cheaper than cleaning a trained model later.

## Quick start (Windows PowerShell)

```powershell
cd D:\july26\intelligent-image-quality-assessment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -e .

python -m iqa generate-samples --output samples
python -m iqa assess --input samples --output reports --copy
python -m pytest
```

Open `reports\report.html` in a browser. Accepted files are copied to `reports\accepted` and rejected files to `reports\rejected`.

## What you should see on the sample set

| File | Expected decision | Why |
|---|---|---|
| `good_sharp.jpg` | Accept (one of the copies is kept) | Sharp, well lit, large enough |
| `good_sharp_copy.jpg` | Reject as duplicate | Same pixels as `good_sharp.jpg` |
| `good_sharp_near.jpg` | Reject as duplicate | Same scene, small brightness/JPEG change |
| `good_pattern_b.jpg` | Accept | Different scene, sharp |
| `dark.jpg` | Reject `DARK` (and usually `LOW_QUALITY`) | Mean brightness and dark-pixel ratio |
| `overexposed.jpg` | Reject `OVEREXPOSED` (and usually `LOW_QUALITY`) | Histogram piled up near 255 |
| `blurry.jpg` | Reject `BLURRY` | Low Laplacian variance |
| `low_resolution.jpg` | Reject `LOW_RESOLUTION` | 64x48 is below 128x128 |

Exact duplicate keeper can be any of the three `good_sharp*` files; the pipeline keeps the highest score, then the largest image.

## Project map

Read in this order:

1. `docs/STUDY_PATH.md` — 2–3 day plan
2. `src/iqa/pipeline.py` — the full flow
3. `src/iqa/analyzers/` — one check per file
4. `docs/CONCEPTS.md` — the math in plain language
5. `docs/ARCHITECTURE.md` — modules and data objects
6. `docs/INTERVIEW_GUIDE.md` — questions you should be able to answer
7. `tests/` — each test is a worked example of expected behavior

```
intelligent-image-quality-assessment/
  config.yaml              thresholds you can retune
  src/iqa/
    pipeline.py            load -> measure -> score -> duplicates -> decide
    cli.py                 command line
    samples.py             synthetic demo images
    analyzers/
      brightness.py        mean + dark histogram mass
      exposure.py          bright histogram tail
      blur.py              variance of the Laplacian
      duplicates.py        perceptual hash + Hamming distance
      resolution.py        minimum width/height
      scorer.py            0-100 score and issue list
    utils/images.py        Pillow load, RGB -> BGR, grayscale
    io/reports.py          JSON, CSV, HTML
  tests/                   unit + pipeline tests
  docs/                    study notes
```

## CLI

```powershell
python -m iqa assess --input path\to\images --output reports --config config.yaml --copy
python -m iqa generate-samples --output samples
```

`--config` is optional. If `config.yaml` is in the current folder, it is used automatically.

## How a decision is made

1. Load the file with Pillow and convert RGB to BGR (OpenCV order).
2. Convert to grayscale.
3. Measure brightness, highlight ratio, Laplacian variance, size, and pHash.
4. Fire hard rules (`DARK`, `BLURRY`, `OVEREXPOSED`, `LOW_RESOLUTION`).
5. Compute a weighted 0–100 score. Below `quality.min_score` adds `LOW_QUALITY`.
6. After every image is scored, cluster near-duplicates and keep one image per cluster.
7. Write reports.

An image is **accepted only when the issue list is empty**.

## Tuning

Default numbers live in `config.yaml`. They work for the synthetic samples. Real cameras differ:

- a noisy night camera needs a lower blur threshold
- a high-key product studio may need a stricter overexposure rule
- phone photos that are resized copies need the duplicate Hamming distance

Label 30–50 images by eye, run the tool, and move one threshold at a time.

## Tests

```powershell
python -m pytest
python -m pytest --cov=iqa --cov-report=term-missing
```

Tests build their own images. No internet download is required.

## Limitations (say these in an interview)

- Laplacian variance also drops on a sharp photo of a blank wall.
- Mean brightness cannot tell "dark scene" from "underexposed by mistake".
- pHash can collide on two images with a similar layout.
- Thresholds are dataset-specific.
- This is classical computer vision, not a learned IQA model such as BRISQUE or a neural net.

Those limits are useful talking points: you know what the metrics measure, and what they do not.

## License

MIT. See `LICENSE`.
