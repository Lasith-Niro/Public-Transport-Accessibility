from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())


def path(key, *parts):
    """Project path from a config key, e.g. path('derived_dir', 'areas.parquet')."""
    return (ROOT / CFG[key]).joinpath(*map(str, parts))
