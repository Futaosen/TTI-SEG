import importlib
from pathlib import Path
from typing import Any, Dict, List
import yaml


def is_importable(target: str) -> bool:
    try:
        mod, cls = target.rsplit(".", 1)
        m = importlib.import_module(mod)
        getattr(m, cls)
        return True
    except Exception:
        return False


def scan_obj(obj: Any, issues: List[Dict], file: Path, path: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else k
            if k in ("class_path", "_target_") and isinstance(v, str):
                if not is_importable(v):
                    issues.append({"file": str(file), "path": p, "target": v})
            else:
                scan_obj(v, issues, file, p)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            scan_obj(item, issues, file, f"{path}[{i}]")


def main():
    config_dir = Path("configs")
    if not config_dir.exists():
        print("configs/ not found")
        return
    issues: List[Dict] = []
    for yml in config_dir.rglob("*.yaml"):
        try:
            with open(yml, "r") as f:
                data = yaml.safe_load(f) or {}
            scan_obj(data, issues, yml)
        except Exception as e:
            print(f"Error reading {yml}: {e}")

    if issues:
        print(f"\n❌ Found {len(issues)} invalid targets:")
        for it in issues:
            print(f"- {it['file']} :: {it['path']} -> {it['target']}")
    else:
        print("\n✅ All _target_ / class_path references are importable")


if __name__ == "__main__":
    main()

