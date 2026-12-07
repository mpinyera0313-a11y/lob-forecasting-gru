"""Assemble an upload-ready ZIP from submission/ and a trained run.

    python -m scripts.build_submission --run training/runs/<run>
    python -m scripts.build_submission --onnx path/to/model.onnx --name label

Copies the run's model.onnx into submission/, checks that the submission
code imports only the standard library, numpy, onnxruntime and its own
modules, and writes dist/submission_<name>.zip with solution.py at the root
plus MODEL_INFO.json for traceability. Then run validation.parity and
validation.bench on the ZIP before uploading.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "submission"
DIST = ROOT / "dist"
SIZE_LIMIT = 20 * 1000 * 1000
ALLOWED_THIRD_PARTY = {"numpy", "onnxruntime"}
EXCLUDE = {"README.md", "__pycache__", ".DS_Store"}


def check_imports(directory: Path) -> list[str]:
    local = {p.stem for p in directory.glob("*.py")} | {p.name for p in directory.iterdir() if p.is_dir()}
    allowed = set(sys.stdlib_module_names) | ALLOWED_THIRD_PARTY | local
    problems = []
    for path in directory.rglob("*.py"):
        tree = ast.parse(path.read_text())
        # Imports under `if __name__ == "__main__":` (local scoring helpers) never run in the scorer.
        main_only = {id(n) for block in ast.walk(tree)
                     if isinstance(block, ast.If) and "__main__" in ast.unparse(block.test)
                     for n in ast.walk(block)}
        for node in ast.walk(tree):
            if id(node) in main_only:
                continue
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            else:
                continue
            problems += [f"{path.relative_to(directory)}:{node.lineno} imports {name}"
                         for name in names if name.split(".")[0] not in allowed]
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="training run directory containing model.onnx")
    source.add_argument("--onnx", help="explicit model.onnx path")
    parser.add_argument("--name", help="ZIP label (default: run directory name)")
    args = parser.parse_args()

    onnx = Path(args.onnx) if args.onnx else Path(args.run) / "model.onnx"
    if not onnx.exists():
        raise SystemExit(f"{onnx} not found")
    name = args.name or (Path(args.run).name if args.run else onnx.stem)
    shutil.copy(onnx, SUBMISSION / "model.onnx")

    problems = check_imports(SUBMISSION)
    if problems:
        raise SystemExit("disallowed imports in submission/:\n  " + "\n  ".join(problems))

    info = {"name": name, "source": str(onnx.resolve().relative_to(ROOT)) if onnx.resolve().is_relative_to(ROOT)
            else str(onnx), "onnx_sha256": hashlib.sha256(onnx.read_bytes()).hexdigest(),
            "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    run_info = onnx.parent / "run_info.json"
    if run_info.exists():
        info["run_info"] = json.loads(run_info.read_text())

    DIST.mkdir(exist_ok=True)
    out = DIST / f"submission_{name}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(SUBMISSION.rglob("*")):
            if path.is_file() and not EXCLUDE & set(path.relative_to(SUBMISSION).parts):
                archive.write(path, path.relative_to(SUBMISSION))
        archive.writestr("MODEL_INFO.json", json.dumps(info, indent=2))
        members = archive.namelist()

    size = out.stat().st_size
    print(f"wrote {out.relative_to(ROOT)} ({size / 1e6:.2f} MB): {', '.join(members)}")
    if "solution.py" not in members:
        raise SystemExit("solution.py is not at the ZIP root")
    if size > SIZE_LIMIT:
        raise SystemExit(f"ZIP exceeds the 20 MB limit ({size / 1e6:.2f} MB)")
    print(f"next: python -m validation.parity --submission {out.relative_to(ROOT)} && "
          f"python -m validation.bench --submission {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
