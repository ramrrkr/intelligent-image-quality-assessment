# Architecture

## Data flow

```
folder of images
      |
      v
list_image_paths()          utils/images.py
      |
      v
load_bgr_image()            Pillow RGB -> OpenCV BGR
      |
      v
to_grayscale()
      |
      +--> brightness_metrics()
      +--> exposure_metrics()
      +--> laplacian_variance()
      +--> perceptual_hash()
      |
      v
ImageMetrics                models.py
      |
      v
collect_issues() + combined_quality_score()
      |
      v
AssessmentResult            per image, duplicates not applied yet
      |
      v
apply_duplicate_rules()     folder-level, needs every hash
      |
      v
FolderReport --> JSON / CSV / HTML  (+ optional file copy)
```

Duplicate detection is **folder-level**. That is why `assess_image()` skips it and `assess_folder()` runs it after every file is measured.

## Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `cli.py` | parse commands, print a table | pipeline, reports, samples |
| `pipeline.py` | orchestration | analyzers, loader, config |
| `analyzers/*` | one measurement or rule | NumPy / OpenCV |
| `config.py` | defaults + YAML merge | PyYAML |
| `models.py` | dataclasses | nothing else in the project |
| `io/reports.py` | persistence | models |
| `samples.py` | synthetic demo set | OpenCV, Pillow |

Analyzers do not read files and do not write reports. That keeps unit tests small: feed a NumPy array, assert a number.

## Decision rule

```
accepted = (no hard-rule issues) AND (score >= min_score) AND (not a duplicate loser)
```

`LOW_QUALITY` is added when the score is low. Duplicate losers get `DUPLICATE` even if they look sharp, because the training set only needs one copy.

## Config

`load_config()` starts from `DEFAULT_CONFIG` and deep-merges YAML. A file that only overrides `blur.laplacian_variance_threshold` keeps every other default.

## Error handling

- Missing input folder → `FileNotFoundError` (CLI lets this surface).
- Unreadable image → that file is rejected with `UNREADABLE`; the rest of the batch continues.
- Unsupported extensions are ignored (`.txt`, `.json`, ...).

## Extension points

If you add a check in an interview take-home:

1. Measure in a new analyzer function.
2. Add a field to `ImageMetrics` if the report should show it.
3. Add a hard rule in `collect_issues`.
4. Add a weight in config if it belongs in the score.
5. Add a unit test with a synthetic array and a pipeline test with a sample file.

Do not put OpenCV calls in `cli.py`. Keep the CLI thin.
