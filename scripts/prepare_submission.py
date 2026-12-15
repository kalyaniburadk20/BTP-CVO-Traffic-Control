"""
Step 11: housekeeping before you submit / share the project.

DRY RUN by default: it only prints what it WOULD do. Pass --apply to act.

What --apply does (and nothing else):
  1. deletes every __pycache__ folder and .pytest_cache (regenerated automatically)
  2. deletes .github/modernize/ (tool-generated agent hooks incl. telemetry
     senders; not part of the project)
  3. deletes three EMPTY, unreferenced files (names listed in EMPTY_FILES);
     it re-checks they are still 0 bytes. Empty __init__.py files are KEPT.
  4. writes requirements.txt with the versions installed in THIS environment
     for every third-party package your code imports (refuses to overwrite)
  5. appends missing ignore patterns to .gitignore (never removes lines)

It only REPORTS (never touches): files larger than 15 MB and the size of
results/raw.

Run from the repository root:
    python scripts/prepare_submission.py            # dry run
    python scripts/prepare_submission.py --apply
"""
from __future__ import annotations

import argparse
import ast
import shutil
import sys
from importlib import metadata
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

EMPTY_FILES = [
    "results/raw/simulation_data.csv",
    "sumo/network/intersection.edg.xml",
    "sumo/network/intersection.nod.xml",
]
GITIGNORE_LINES = [
    "__pycache__/",
    ".pytest_cache/",
    ".github/modernize/",
    "*.bak_before_regret",
]
SKIP_DIRS = {".git", ".venv", "venv", "env", "node_modules", "results"}
LARGE_MB = 15


def human(n):
    return f"{n / 1e6:.1f} MB"


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def find_dirs(root: Path, name: str):
    found = []
    for p in root.rglob(name):
        if ".git" in p.relative_to(root).parts[:1]:
            continue
        if p.is_dir():
            found.append(p)
    return found


def imported_modules(root: Path):
    """Top-level module names imported by project code."""
    mods = set()
    for folder in ("src", "scripts", "tests"):
        for path in (root / folder).rglob("*.py") if (root / folder).is_dir() else []:
            try:
                tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            except (SyntaxError, UnicodeDecodeError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    mods.update(a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0 \
                        and node.module:
                    mods.add(node.module.split(".")[0])
    for path in root.glob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 \
                    and node.module:
                mods.add(node.module.split(".")[0])
    return mods


def third_party_requirements(root: Path):
    local = {p.name for p in root.iterdir() if p.is_dir()} | \
            {p.stem for p in root.glob("*.py")}
    dist_map = metadata.packages_distributions()
    reqs, missing = {}, []
    for mod in sorted(imported_modules(root)):
        if mod in sys.stdlib_module_names or mod in local or mod == "__future__":
            continue
        dists = dist_map.get(mod)
        if not dists:
            missing.append(mod)
            continue
        name = dists[0]
        reqs[name] = metadata.version(name)
    return reqs, missing


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--root", default=str(DEFAULT_ROOT),
                        help="project root (default: parent of scripts/)")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    mode = "APPLY" if args.apply else "DRY RUN (nothing will be changed)"
    print(f"{mode}\nproject root: {root}\n")

    # 1. caches
    caches = find_dirs(root, "__pycache__") + find_dirs(root, ".pytest_cache")
    print(f"[1] cache folders: {len(caches)}")
    for p in caches[:5]:
        print(f"      {p.relative_to(root)}")
    if len(caches) > 5:
        print(f"      ... and {len(caches) - 5} more")
    if args.apply:
        for p in caches:
            shutil.rmtree(p, ignore_errors=True)

    # 2. tool-generated .github/modernize
    modernize = root / ".github" / "modernize"
    if modernize.is_dir():
        n = sum(1 for f in modernize.rglob("*") if f.is_file())
        print(f"[2] .github/modernize: {n} tool-generated files "
              f"(agent hooks / telemetry senders)")
        if args.apply:
            shutil.rmtree(modernize)
    else:
        print("[2] .github/modernize: not present")

    # 3. empty unreferenced files
    print("[3] empty unreferenced files:")
    for rel in EMPTY_FILES:
        p = root / rel
        if not p.is_file():
            print(f"      {rel}: not present")
        elif p.stat().st_size != 0:
            print(f"      {rel}: NOT empty ({p.stat().st_size} bytes) - kept")
        else:
            print(f"      {rel}: empty -> remove")
            if args.apply:
                p.unlink()

    # 4. requirements.txt
    reqs, missing = third_party_requirements(root)
    print(f"[4] requirements.txt: {len(reqs)} third-party packages detected")
    for name, version in reqs.items():
        print(f"      {name}=={version}")
    if missing:
        print(f"      (imports with no installed distribution, check by hand: "
              f"{', '.join(missing)})")
    target = root / "requirements.txt"
    if target.exists():
        print("      requirements.txt already exists - not overwritten")
    elif args.apply:
        header = (f"# Generated by scripts/prepare_submission.py "
                  f"(Python {sys.version.split()[0]})\n"
                  f"# SUMO itself must be installed separately and be "
                  f"importable as traci.\n")
        target.write_text(
            header + "".join(f"{n}=={v}\n" for n, v in reqs.items()),
            encoding="utf-8")
        print("      written requirements.txt")

    # 5. .gitignore
    gi = root / ".gitignore"
    existing = gi.read_text(encoding="utf-8-sig").splitlines() if gi.exists() else []
    to_add = [l for l in GITIGNORE_LINES if l not in existing]
    print(f"[5] .gitignore: {len(to_add)} pattern(s) to append: {to_add}")
    if args.apply and to_add:
        with gi.open("a", encoding="utf-8") as handle:
            if existing and existing[-1] != "":
                handle.write("\n")
            handle.write("\n".join(to_add) + "\n")

    # report only
    print(f"\n[info] files larger than {LARGE_MB} MB (not touched):")
    big = []
    for p in root.rglob("*"):
        if p.is_file() and ".git" not in p.relative_to(root).parts[:1]:
            size = p.stat().st_size
            if size > LARGE_MB * 1e6:
                big.append((size, p))
    for size, p in sorted(big, reverse=True):
        print(f"      {human(size):>9}  {p.relative_to(root)}")
    raw = root / "results" / "raw"
    if raw.is_dir():
        runs = sum(1 for d in raw.iterdir() if d.is_dir())
        print(f"[info] results/raw: {runs} run folders, {human(dir_size(raw))}")
    print("\nConsider Git LFS or a separate download link for the model files, "
          "and sharing results/raw separately from the code.")
    if not args.apply:
        print("\nDRY RUN finished. Re-run with --apply to perform the "
              "actions above.")


if __name__ == "__main__":
    main()