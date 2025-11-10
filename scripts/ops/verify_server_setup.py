#!/usr/bin/env python3
"""
Verify server setup for TTI-Seg.

Checks:
- PyTorch + CUDA availability and GPU info
- Hydra config composition with paths=server
- Basic project import sanity
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def check_torch_cuda() -> None:
    import torch

    print_header("PyTorch / CUDA Verification")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Torch:  {torch.__version__}")
    print(f"CUDA build version: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    n = torch.cuda.device_count()
    print(f"GPU count: {n}")
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print(f"  [{i}] {p.name} | {p.total_memory/1024/1024/1024:.1f} GB")


def check_hydra_compose() -> None:
    print_header("Hydra Config Composition (paths=server)")
    from omegaconf import OmegaConf

    # Go two levels up from scripts/ops to project root, then into configs
    configs_dir = (Path(__file__).resolve().parents[2] / "configs").resolve()
    paths_file = configs_dir / "paths" / "server.yaml"
    if not paths_file.exists():
        raise FileNotFoundError(f"Missing paths config: {paths_file}")

    print(f"Loading: {paths_file}")
    raw = paths_file.read_text()
    # Replace Hydra interpolation fallback with concrete path to avoid resolver dependency
    project_root = os.environ.get("TTI_SEG_ROOT", str(configs_dir.parent))
    raw = raw.replace("${oc.env:TTI_SEG_ROOT,${hydra:runtime.cwd}}", project_root)
    paths_node = OmegaConf.create(raw)
    cfg = OmegaConf.create({"paths": paths_node})

    for k in [
        "root_dir",
        "data_dir",
        "raw_dir",
        "processed_dir",
        "experiments_dir",
        "checkpoints_dir",
        "logs_dir",
    ]:
        from omegaconf import OmegaConf as _OC
        v = _OC.select(cfg, f"paths.{k}")
        print(f"  {k}: {v}")


def check_imports() -> None:
    print_header("Project Import Sanity")
    try:
        import tti_seg  # noqa: F401
        from tti_seg.data.data_module import TTISegDataModule  # noqa: F401
        print("✅ Imports OK")
    except Exception as e:  # pragma: no cover
        print(f"❌ Import failed: {e}")
        raise


def main() -> None:
    project_root = Path(__file__).parent.parent
    os.chdir(project_root)

    check_torch_cuda()
    check_hydra_compose()
    check_imports()

    print("\n" + "=" * 80)
    print("✅ Server verification PASSED")
    print("=" * 80)


if __name__ == "__main__":
    main()
