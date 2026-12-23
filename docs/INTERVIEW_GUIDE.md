# Interview guide

Practice answering these without looking at the code. Then open the matching file and check yourself.

## Problem framing

**Q: Why assess image quality before training?**  
A: Bad labels are not the only training-data bug. Dark, blurry, duplicated, and tiny images change the data distribution. Duplicates overweight one scene. Blur teaches the model that smeared edges are normal.

**Q: Where would this sit in a pipeline?**  
A: After ingest / decode, before annotation or training. Rejected files go to a review bucket, not silently into the trainer.

## Algorithms

**Q: How do you detect a dark image?**  
A: Mean grayscale brightness plus the fraction of pixels below a dark cutoff. Histogram mass on the left is the same idea.

**Q: How do you detect blur?**  
A: Variance of the Laplacian on grayscale. Sharp edges create high second-derivative responses. Low variance means few sharp edges.

**Q: Why resize before the Laplacian?**  
A: Variance depends on resolution. Normalizing width makes one threshold usable across image sizes.

**Q: How do you detect overexposure?**  
A: Fraction of pixels near 255, plus a high mean so a small lamp does not fail the whole frame.

**Q: Why perceptual hash instead of MD5?**  
A: MD5 changes if one byte changes. Training duplicates are often re-encoded or resized. pHash compares coarse structure via DCT.

**Q: What is Hamming distance here?**  
A: The number of differing bits between two 64-bit pHashes. 0 is identical structure. Small distances are near-duplicates.

**Q: How do you pick which duplicate to keep?**  
A: Highest quality score, then larger pixel count. The others are rejected with `duplicate_of` pointing at the keeper.

## Engineering

**Q: Why dataclasses?**  
A: The report fields stay named and typed. Dictionaries would work, but they hide missing keys until runtime.

**Q: Why a YAML config?**  
A: Thresholds are not universal. Camera, lighting, and resolution change them. Code should not need a rewrite for a retune.

**Q: Why Pillow and OpenCV together?**  
A: Pillow is reliable for file I/O. OpenCV has Laplacian, DCT, and fast array ops. The loader converts RGB to BGR once.

**Q: How do you test this without a photo dataset?**  
A: Draw synthetic scenes with OpenCV: darken, blur, clip highlights, shrink, copy. Each planted defect has a test.

**Q: What happens if one file is corrupt?**  
A: That file is rejected as `UNREADABLE`. The batch continues.

## Limits and follow-ups

**Q: When does Laplacian variance fail?**  
A: Low-texture scenes (blank wall, clear sky) look "blurry". Motion blur on a busy scene can still score moderate. You would add a second metric or a learned model if that shows up in review.

**Q: How would you productionize this?**  
A: Batch job or queue worker, store metrics per image id, dashboard reject rates, human review of borderline scores, periodic threshold calibration on labeled samples.

**Q: What would you monitor?**  
A: Reject rate by reason, score distribution, unreadable count, duplicate cluster sizes, and drift after a camera firmware change.

**Q: Classical CV vs a neural IQA model?**  
A: Start with explainable metrics. If false rejects stay high, train or adopt a no-reference IQA model and keep the same accept/reject report so the rest of the pipeline does not change.

## Live coding prompts you might get

1. Write a function that returns Laplacian variance for a file path.
2. Given two images, return whether they are near-duplicates.
3. Given a folder, write a CSV of filename, brightness, blur score, accepted.
4. A test is failing because OpenCV and Pillow channel order was mixed. Find it.

For each prompt, talk through inputs, grayscale conversion, the metric, the threshold, and one failure case.

## Short project pitch (45 seconds)

"I built a training-data gate that screens a folder of images before labeling. It measures brightness and highlight clipping from the grayscale histogram, blur from Laplacian variance, and near-duplicates from perceptual hashes. Each check lives in its own module, thresholds sit in YAML, and the CLI writes JSON, CSV, and HTML. I used synthetic images so tests plant darkness, blur, overexposure, low resolution, and duplicates without downloading a dataset. The metrics are explainable, and I can say where they fail, for example Laplacian variance on a blank wall."
