"""Apply Change 4: verify every required experiment log before marking a run complete.

This is a guarded source-only patch. It does not run SUMO or edit result files.
Run from the repository root:
    python scripts/apply_change4_run_completeness.py
"""
from __future__ import annotations

import ast
import csv
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TARGET = Path("scripts/run_regret_experiment.py")
BACKUP = TARGET.with_name(TARGET.name + ".bak_before_change4")

NEW_FUNCTION = '''def is_complete(directory: Path, strategy=None, belief_correction_mode="none") -> bool:
    """Return True only when every log required by this run is complete.

    Baseline runs require traffic/acquisition logs. CVO-family runs also
    require CVO/decision logs; predictive-control runs require their
    belief-correction log as well. Row counts are checked without requiring
    a particular CSV schema, so already-completed legacy results remain valid.
    """
    required_files = ["traffic.csv", "acquisition.csv"]

    if strategy in ("cvo", "regret"):
        required_files.extend(("cvo.csv", "decision.csv"))
        if belief_correction_mode in (
            "predictive_control",
            "predictive_control_rounded",
        ):
            required_files.append("belief_correction.csv")

    for filename in required_files:
        path = directory / filename
        if not path.is_file():
            return False
        try:
            row_count = len(read_csv(path))
        except (OSError, csv.Error, UnicodeError, ValueError):
            return False
        if row_count != EXPECTED_ROWS:
            return False

    return True
'''


def self_test(function_node: ast.FunctionDef) -> None:
    """Test the new function with tiny synthetic CSVs; no project data touched."""
    module = ast.Module(body=[function_node], type_ignores=[])
    code = compile(module, str(TARGET), "exec")

    def test_read_csv(path: Path):
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            return list(csv.DictReader(handle))

    namespace = {
        "Path": Path,
        "EXPECTED_ROWS": 3,
        "read_csv": test_read_csv,
        "csv": csv,
    }
    exec(code, namespace)
    check = namespace["is_complete"]

    def write_rows(folder: Path, name: str, count: int):
        with (folder / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sample"])
            for value in range(count):
                writer.writerow([value])

    with tempfile.TemporaryDirectory(prefix="cvo_change4_test_") as temp:
        folder = Path(temp)
        write_rows(folder, "traffic.csv", 3)
        write_rows(folder, "acquisition.csv", 3)

        assert check(folder, "always", "none") is True
        assert check(folder, "regret", "none") is False

        write_rows(folder, "cvo.csv", 3)
        write_rows(folder, "decision.csv", 3)
        assert check(folder, "regret", "none") is True

        write_rows(folder, "decision.csv", 2)
        assert check(folder, "regret", "none") is False
        write_rows(folder, "decision.csv", 3)

        assert check(folder, "regret", "predictive_control") is False
        write_rows(folder, "belief_correction.csv", 3)
        assert check(folder, "regret", "predictive_control") is True


def main() -> None:
    if not TARGET.is_file():
        sys.exit(f"Run from the repository root; not found: {TARGET}")
    if BACKUP.exists():
        sys.exit(f"Backup already exists; refusing to continue: {BACKUP}")

    raw = TARGET.read_bytes()
    had_bom = raw.startswith(b"\xef\xbb\xbf")
    original = raw.decode("utf-8-sig")
    had_crlf = "\r\n" in original
    normalized = original.replace("\r\n", "\n")

    lines = normalized.splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines)
              if line.startswith("def is_complete(")]
    if len(starts) != 1:
        sys.exit(
            "PATCH ABORTED: expected exactly one top-level is_complete() "
            f"definition, found {len(starts)}. No files changed."
        )

    start = starts[0]
    ends = [i for i in range(start + 1, len(lines))
            if lines[i].startswith("def metrics(")]
    if len(ends) != 1:
        sys.exit(
            "PATCH ABORTED: could not find the next top-level def metrics() "
            "after is_complete(). No files changed."
        )
    end = ends[0]

    new_text = "".join(lines[:start]) + NEW_FUNCTION + "\n\n" + "".join(lines[end:])

    # All three call sites are inside functions that have `strategy` in scope.
    old_call = "is_complete(directory)"
    call_count = new_text.count(old_call)
    if call_count != 3:
        sys.exit(
            "PATCH ABORTED: expected exactly three is_complete(directory) "
            f"calls, found {call_count}. No files changed."
        )
    new_text = new_text.replace(
        old_call,
        'is_complete(directory, strategy, _MODE["value"])',
    )

    # Replace the destructive recovery suggestion with non-destructive guidance.
    incomplete_message = re.compile(
        r'(?m)^\s*sys\.exit\(f"Incomplete run folder found; delete it to redo: "\s*\n'
        r'\s*f"\{directory\}"\)\s*$'
    )
    replacement_message = (
        '            sys.exit(\n'
        '                f"Incomplete run folder found (a required log is missing or truncated): {directory}\\n"\n'
        '                "Nothing was changed. Preserve this folder and inspect or back it up "\n'
        '                "before deciding how to recover."\n'
        '            )'
    )
    new_text, message_count = incomplete_message.subn(
        lambda _match: replacement_message,
        new_text,
    )
    if message_count != 1:
        sys.exit(
            "PATCH ABORTED: expected exactly one incomplete-folder delete "
            f"message, found {message_count}. No files changed."
        )

    try:
        tree = ast.parse(new_text, filename=str(TARGET))
        funcs = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef)
                 and node.name == "is_complete"]
        if len(funcs) != 1:
            raise SyntaxError("updated is_complete() definition not unique")
        self_test(funcs[0])
    except Exception as exc:
        sys.exit(f"PATCH ABORTED during validation: {exc}. No files changed.")

    output = new_text.replace("\n", "\r\n") if had_crlf else new_text
    shutil.copy2(TARGET, BACKUP)
    TARGET.write_bytes((b"\xef\xbb\xbf" if had_bom else b"") + output.encode("utf-8"))

    check = subprocess.run(
        [sys.executable, "-m", "py_compile", str(TARGET)],
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        shutil.copy2(BACKUP, TARGET)
        sys.exit(
            "PATCH ROLLED BACK: py_compile failed. Original restored from "
            f"{BACKUP}.\n{check.stderr}"
        )

    print("UPDATED scripts\\run_regret_experiment.py")
    print(f"BACKUP  {BACKUP}")
    print("VERIFIED: syntax compilation")
    print("VERIFIED: synthetic tests for baseline, CVO/regret, truncated logs, and predictive-control logs")
    print("No SUMO simulations were run.")
    print("No existing results files were read or modified.")
    print("Scheduling policy and completed experiment results remain unchanged.")


if __name__ == "__main__":
    main()
