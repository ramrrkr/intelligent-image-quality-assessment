# Study path (2–3 days)

Use this as a reading and practice plan. Do not try to memorize the code. After each step, close the file and explain the idea out loud.

## Day 1 — metrics

**Goal:** compute one number that matches what your eyes see.

1. Read `docs/CONCEPTS.md` sections on histograms, brightness, and blur.
2. Read `src/iqa/utils/images.py`. Note the RGB vs BGR conversion.
3. Read `brightness.py`, `exposure.py`, and `blur.py`.
4. Run:

   ```powershell
   python -m iqa generate-samples --output samples
   pytest tests/test_brightness.py tests/test_exposure.py tests/test_blur.py
   ```

5. Exercise: open `dark.jpg` and `good_sharp.jpg`, print their mean brightness, and confirm the dark file is lower.
6. Exercise: change `laplacian_variance_threshold` in `config.yaml` to `5` and re-run assess. `blurry.jpg` may start to pass. Put the value back.

**Interview check:** "Why variance of the Laplacian, not just the average pixel value?"

## Day 2 — duplicates and the pipeline

**Goal:** follow one image from disk to accept/reject.

1. Read `duplicates.py` and the pHash section of `CONCEPTS.md`.
2. Read `scorer.py`, then `pipeline.py` from top to bottom.
3. Run `pytest tests/test_duplicates.py tests/test_pipeline.py`.
4. Open `reports/report.json` after an assess run. Find `perceptual_hash` for the three `good_sharp*` files.
5. Exercise: add a seventh issue type of your own, for example `LOW_CONTRAST` using histogram spread (`gray.std()`). Write one test for it.

**Interview check:** "Why not use MD5 to find duplicate training images?"

## Day 3 — product thinking

**Goal:** talk about using this before model training, not only about OpenCV calls.

1. Read `docs/ARCHITECTURE.md` and `docs/INTERVIEW_GUIDE.md`.
2. Run the full test suite with coverage.
3. Point the CLI at a folder of your own photos.
4. Write a short note: which threshold you would change first for warehouse pallet cameras, and why.
5. Optional: sketch how you would replace the hand-tuned score with a small trained classifier later, while keeping the same report format.

**Interview check:** "What would you log in production if reject-rate suddenly jumped from 8% to 40%?"

## Suggested speaking outline (3 minutes)

1. Problem: bad images poison training.
2. Checks: brightness histogram, Laplacian blur, highlight clipping, pHash duplicates, resolution.
3. Design: one analyzer per file, config thresholds, reports.
4. Limits: blank-wall blur false positive, dataset-specific thresholds.
5. Next step: tune on labeled camera samples, then consider a learned IQA model.
