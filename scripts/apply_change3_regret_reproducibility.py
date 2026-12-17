from __future__ import annotations

import difflib
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "src" / "ml" / "train_regret_scorer.py"
SCORER = ROOT / "src" / "acquisition" / "regret_scorer.py"
TARGETS = (TRAIN, SCORER)
BACKUP_SUFFIX = ".bak_before_change3"


def read_preserving_format(path: Path):
    raw = path.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    crlf = "\r\n" in text
    return text.replace("\r\n", "\n"), bom, crlf


def restore_format(text: str, bom: bool, crlf: bool) -> bytes:
    if crlf:
        text = text.replace("\n", "\r\n")
    return (b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8")


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"PATCH ABORTED: '{label}' matched {count} times; expected exactly 1."
        )
    return text.replace(old, new, 1)


def patch_train(text: str) -> str:
    text = replace_once(
        text,
        """Run from the repository root:\n    python -m src.ml.train_regret_scorer\n\nOutputs (all new files; existing files are never overwritten):\n    results/processed/ml/regret_scorer_dataset.csv\n    results/processed/ml/regret_scorer_capture.csv\n    results/processed/ml/regret_scorer_hgb.joblib\n""",
        """Run from the repository root:\n    python -m src.ml.train_regret_scorer\n\nTo reproduce without touching the committed outputs, use a new directory:\n    python -m src.ml.train_regret_scorer --output-dir results/processed/ml/reproduction\n\nOutputs (existing files are never overwritten):\n    <output-dir>/regret_scorer_dataset.csv\n    <output-dir>/regret_scorer_capture.csv\n    <output-dir>/regret_scorer_hgb.joblib\n""",
        "document safe output directory in module docstring",
    )
    text = replace_once(
        text,
        "from pathlib import Path\n",
        "import argparse\nfrom pathlib import Path\n",
        "add argparse import to training module",
    )
    text = replace_once(
        text,
        """def build_dataset():\n    fresh = pd.read_csv(FRESH_DATASET)\n""",
        """def build_dataset(fresh_dataset=FRESH_DATASET):\n    fresh = pd.read_csv(fresh_dataset)\n""",
        "allow explicit source dataset path",
    )
    text = replace_once(
        text,
        """def main():\n    refuse_overwrite(REGRET_DATASET, CAPTURE_PATH, MODEL_PATH)\n    rng = np.random.default_rng(0)\n\n    d = build_dataset()\n    d.to_csv(REGRET_DATASET, index=False)\n""",
        """def main(argv=None):\n    parser = argparse.ArgumentParser(\n        description=\"Train the stale-belief regret scorer without overwriting existing artifacts.\"\n    )\n    parser.add_argument(\n        \"--fresh-dataset\", type=Path, default=FRESH_DATASET,\n        help=\"input dataset generated from the original CVO runs\",\n    )\n    parser.add_argument(\n        \"--output-dir\", type=Path, default=OUT_DIR,\n        help=(\"directory for the generated dataset, capture report, and model; \"\n              \"existing files are never overwritten\"),\n    )\n    args = parser.parse_args(argv)\n\n    output_dir = args.output_dir\n    output_dir.mkdir(parents=True, exist_ok=True)\n    regret_dataset = output_dir / REGRET_DATASET.name\n    capture_path = output_dir / CAPTURE_PATH.name\n    model_path = output_dir / MODEL_PATH.name\n    refuse_overwrite(regret_dataset, capture_path, model_path)\n    rng = np.random.default_rng(0)\n\n    d = build_dataset(args.fresh_dataset)\n    d.to_csv(regret_dataset, index=False)\n""",
        "add non-destructive training output options",
    )
    text = replace_once(
        text,
        "cap.to_csv(CAPTURE_PATH, index=False)",
        "cap.to_csv(capture_path, index=False)",
        "write capture report to selected output directory",
    )
    text = replace_once(
        text,
        """    joblib.dump({\"model\": final, \"features\": FEATURES, \"target\": \"regret\"},\n                MODEL_PATH)\n    print(f\"\\nsaved: {REGRET_DATASET}\\nsaved: {CAPTURE_PATH}\\n\"\n          f\"saved: {MODEL_PATH}\")\n""",
        """    joblib.dump({\"model\": final, \"features\": FEATURES, \"target\": \"regret\"},\n                model_path)\n    print(f\"\\nsaved: {regret_dataset}\\nsaved: {capture_path}\\n\"\n          f\"saved: {model_path}\")\n""",
        "write model and report paths to selected output directory",
    )
    return text


def patch_scorer(text: str) -> str:
    text = replace_once(
        text,
        "from pathlib import Path\n",
        "import argparse\nfrom pathlib import Path\n",
        "add argparse import to scorer module",
    )
    text = replace_once(
        text,
        """def _self_test():\n    import json\n    import time\n    from types import SimpleNamespace\n\n    from src.perception.belief import Belief\n\n    dataset_path = Path(\"results/processed/ml/regret_scorer_dataset.csv\")\n    dataset = pd.read_csv(dataset_path)\n    scorer = RegretScorer()\n""",
        """def _self_test(\n    model_path=MODEL_PATH,\n    dataset_path=Path(\"results/processed/ml/regret_scorer_dataset.csv\"),\n):\n    import json\n    import time\n    from types import SimpleNamespace\n\n    from src.perception.belief import Belief\n\n    dataset = pd.read_csv(dataset_path)\n    scorer = RegretScorer(model_path=model_path)\n""",
        "allow self-test to load a separately reproduced model and dataset",
    )
    text = replace_once(
        text,
        """            # Ranking agreement (ignore ties by comparing score values).\n            lv = sorted(live.values(), reverse=True)[:2]\n            ov = sorted(off.values(), reverse=True)[:2]\n            top2_same += int(np.allclose(lv, ov))\n""",
        """            # Compare the identities selected by the top-two ranking.\n            live_top2 = set(sorted(live, key=live.get, reverse=True)[:2])\n            offline_top2 = set(sorted(off, key=off.get, reverse=True)[:2])\n            top2_same += int(live_top2 == offline_top2)\n""",
        "compare top-two intersection identities in parity self-test",
    )
    text = replace_once(
        text,
        """if __name__ == \"__main__\":\n    _self_test()\n""",
        """if __name__ == \"__main__\":\n    parser = argparse.ArgumentParser(\n        description=\"Replay the logged beliefs and verify live/offline regret-score parity.\"\n    )\n    parser.add_argument(\"--model-path\", type=Path, default=MODEL_PATH)\n    parser.add_argument(\n        \"--dataset-path\", type=Path,\n        default=Path(\"results/processed/ml/regret_scorer_dataset.csv\"),\n    )\n    args = parser.parse_args()\n    _self_test(model_path=args.model_path, dataset_path=args.dataset_path)\n""",
        "expose model and dataset paths for the self-test CLI",
    )
    return text


def main():
    for path in TARGETS:
        if not path.is_file():
            sys.exit(f"Required file not found: {path}. Run from repository root.")
        backup = path.with_name(path.name + BACKUP_SUFFIX)
        if backup.exists():
            sys.exit(f"Backup already exists; refusing to overwrite: {backup}")

    originals = {}
    metadata = {}
    try:
        for path in TARGETS:
            content, bom, crlf = read_preserving_format(path)
            originals[path] = content
            metadata[path] = (bom, crlf)

        patched = {
            TRAIN: patch_train(originals[TRAIN]),
            SCORER: patch_scorer(originals[SCORER]),
        }

        # Compile before writing anything.
        for path, content in patched.items():
            compile(content, str(path), "exec")

    except Exception as exc:
        sys.exit(str(exc))

    backups = {}
    try:
        for path in TARGETS:
            backup = path.with_name(path.name + BACKUP_SUFFIX)
            shutil.copy2(path, backup)
            backups[path] = backup

        for path, content in patched.items():
            bom, crlf = metadata[path]
            path.write_bytes(restore_format(content, bom, crlf))

        # Syntax checks and import checks; no training or simulation is run.
        for path in TARGETS:
            py_compile.compile(str(path), doraise=True)

        checks = [
            [sys.executable, "-m", "src.ml.train_regret_scorer", "--help"],
            [sys.executable, "-m", "src.acquisition.regret_scorer", "--help"],
        ]
        for command in checks:
            result = subprocess.run(
                command, cwd=ROOT, capture_output=True, text=True
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"Validation failed: {' '.join(command)}\n{result.stderr}"
                )

    except Exception as exc:
        for path in TARGETS:
            if path in backups:
                shutil.copy2(backups[path], path)
        sys.exit(
            f"Validation failed; original source files were restored.\n{exc}\n"
            f"Safety backups retained: {', '.join(str(p) for p in backups.values())}"
        )

    for path in TARGETS:
        before = originals[path].splitlines()
        after = patched[path].splitlines()
        diff = list(difflib.unified_diff(before, after, lineterm="", n=0))
        added = sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))
        removed = sum(1 for line in diff if line.startswith("-") and not line.startswith("---"))
        print(f"UPDATED {path.relative_to(ROOT)}: +{added} / -{removed} lines")
        print(f"BACKUP  {backups[path].relative_to(ROOT)}")

    print("\nCHANGE 3 APPLIED AND VERIFIED.")
    print("Validated: Python compilation and both --help commands.")
    print("No training, SUMO simulation, or existing-results modification was performed.")
    print("To reproduce in a separate folder, run:")
    print("  python -m src.ml.train_regret_scorer --output-dir results/processed/ml/reproduction")
    print("Then verify that model with:")
    print("  python -m src.acquisition.regret_scorer --model-path results/processed/ml/reproduction/regret_scorer_hgb.joblib --dataset-path results/processed/ml/reproduction/regret_scorer_dataset.csv")


if __name__ == "__main__":
    main()
