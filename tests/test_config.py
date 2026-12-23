from pathlib import Path

from iqa.config import load_config


def test_default_config_has_expected_sections():
    config = load_config()
    assert "brightness" in config
    assert "blur" in config
    assert config["duplicates"]["max_hamming_distance"] == 6


def test_yaml_override_merges_nested_values(tmp_path: Path):
    config_path = tmp_path / "custom.yaml"
    config_path.write_text("blur:\n  laplacian_variance_threshold: 12.5\n", encoding="utf-8")
    config = load_config(config_path)
    assert config["blur"]["laplacian_variance_threshold"] == 12.5
    assert config["blur"]["resize_width"] == 640
