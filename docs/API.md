# API

## CLI

### `python -m iqa generate-samples`

| Flag | Default | Meaning |
|---|---|---|
| `--output` | `samples` | folder for synthetic images |

### `python -m iqa assess`

| Flag | Default | Meaning |
|---|---|---|
| `--input` | required | folder to scan (recursive) |
| `--output` | `reports` | report folder |
| `--config` | `config.yaml` if present | threshold file |
| `--copy` | off | copy files into `accepted/` and `rejected/` |

Exit code `0` means the run finished. Rejected images are a normal result, not a process failure.

## Python

```python
from iqa.config import load_config
from iqa.pipeline import assess_folder, assess_image

config = load_config("config.yaml")
one = assess_image("samples/good_sharp.jpg", config)
folder = assess_folder("samples", config)

print(one.accepted, one.quality_score)
print(folder.accepted, folder.rejected)
print(folder.to_dict())
```

### `ImageMetrics`

`path`, `width`, `height`, `mean_brightness`, `dark_pixel_ratio`, `bright_pixel_ratio`, `laplacian_variance`, `perceptual_hash`

### `AssessmentResult`

`metrics`, `issues`, `quality_score`, `accepted`, `duplicate_of`

### Issue codes

| Code | Meaning |
|---|---|
| `DARK` | too dark |
| `OVEREXPOSED` | clipped highlights |
| `BLURRY` | low Laplacian variance |
| `LOW_RESOLUTION` | below min width or height |
| `LOW_QUALITY` | combined score below minimum |
| `DUPLICATE` | near-duplicate of a kept image |
| `UNREADABLE` | file could not be decoded |

## Report files

- `report.json` — full nested result
- `report.csv` — one row per image
- `report.html` — browser summary
