"""
Step 3: add a "regret" acquisition strategy to src/experiments/network_runner.py.

What the patch does (nothing else is touched):
  * registers "regret" in STRATEGIES and defines CVO_FAMILY = ("cvo", "regret")
  * lets the regret strategy reuse the existing CVO pipeline
    (planner, forced 10 s refresh, budget, cvo.csv / decision.csv logging)
  * in run_network_experiment, replaces the binary CVO value by the learned
    predicted regret (scaled to [0, 1]) and uses a configurable threshold
    instead of the fixed observation cost
  * run_network_pilot is left unchanged

Safety: every edit must match exactly once or nothing is written; the original
is saved as network_runner.py.bak_before_regret; if the patched module cannot
be imported the original is restored automatically.

Run from the repository root:
    python scripts/apply_regret_patch.py
"""
import difflib
import shutil
import subprocess
import sys
from pathlib import Path

TARGET = Path("src/experiments/network_runner.py")
BACKUP = TARGET.with_name(TARGET.name + ".bak_before_regret")
EXPERIMENT_MARKER = "def run_network_experiment("

# (label, old, new, only_in_experiment_function)
EDITS = [
    (
        "register strategy",
        '''STRATEGIES = [
    "always",
    "periodic",
    "state_change",
    "aoi",
    "cvo"
]
''',
        '''STRATEGIES = [
    "always",
    "periodic",
    "state_change",
    "aoi",
    "cvo",
    "regret"
]

# Strategies that use the CVO-style planner / logging pipeline.
CVO_FAMILY = ("cvo", "regret")
''',
        False,
    ),
    (
        "allow predictive control with regret",
        '''        and strategy != "cvo"
    ):''',
        '''        and strategy not in CVO_FAMILY
    ):''',
        False,
    ),
    (
        "no baseline policies for regret",
        '''    if strategy != "cvo":

        baseline_policies = (''',
        '''    if strategy not in CVO_FAMILY:

        baseline_policies = (''',
        False,
    ),
    (
        "create scorer in initialize_network_run",
        '''    # --------------------------------------------------
    # BASELINE POLICIES
    # --------------------------------------------------

    baseline_policies = None
''',
        '''    # --------------------------------------------------
    # REGRET SCORER (learned observation scoring)
    # --------------------------------------------------

    regret_scorer = None

    if strategy == "regret":

        from src.acquisition.regret_scorer import RegretScorer

        regret_scorer = RegretScorer()

    # --------------------------------------------------
    # BASELINE POLICIES
    # --------------------------------------------------

    baseline_policies = None
''',
        False,
    ),
    (
        "expose scorer in run_state",
        '''        "baseline_policies":
            baseline_policies,
''',
        '''        "baseline_policies":
            baseline_policies,

        "regret_scorer":
            regret_scorer,
''',
        False,
    ),
    (
        "score all intersections once per step",
        '''            if strategy == "cvo":

                for intersection_id in INTERSECTIONS:

                    belief = run_state[
                        "beliefs"
                    ][intersection_id]
''',
        '''            if strategy in CVO_FAMILY:

                regret_scores = None

                if strategy == "regret":
                    regret_scores = run_state[
                        "regret_scorer"
                    ].score_normalized(
                        run_state["beliefs"],
                        current_time
                    )

                for intersection_id in INTERSECTIONS:

                    belief = run_state[
                        "beliefs"
                    ][intersection_id]
''',
        True,
    ),
    (
        "use predicted regret as the score",
        '''                        controller=controller
                    )

                    decision_margin = (''',
        '''                        controller=controller
                    )

                    if strategy == "regret":
                        cvo = regret_scores[intersection_id]

                    decision_margin = (''',
        True,
    ),
    (
        "regret threshold replaces fixed cost",
        '''                selected = (
                    run_state[
                        "planner"
                    ].select_intersections(''',
        '''                if strategy == "regret":
                    regret_threshold = config.get(
                        "regret", {}
                    ).get("threshold", 0.0)
                    cost_values = {
                        i: regret_threshold
                        for i in INTERSECTIONS
                    }

                selected = (
                    run_state[
                        "planner"
                    ].select_intersections(''',
        True,
    ),
    (
        "log decisions for regret too",
        '''                if strategy == "cvo":

                    run_state[
                        "loggers"
                    ]["decision"].log(''',
        '''                if strategy in CVO_FAMILY:

                    run_state[
                        "loggers"
                    ]["decision"].log(''',
        True,
    ),
]


def main():
    if not TARGET.is_file():
        sys.exit(f"Run from the repo root; not found: {TARGET}")
    if BACKUP.exists():
        sys.exit(f"Backup already exists, refusing to continue: {BACKUP}")

    raw = TARGET.read_bytes()
    had_bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    crlf = "\r\n" in text
    work = text.replace("\r\n", "\n")

    if "CVO_FAMILY" in work:
        print("Already patched; nothing to do.")
        return

    cut = work.index(EXPERIMENT_MARKER)
    head, tail = work[:cut], work[cut:]

    for label, old, new, only_tail in EDITS:
        part = tail if only_tail else head
        count = part.count(old)
        if count != 1:
            sys.exit(
                f"PATCH ABORTED (nothing written): edit '{label}' matched "
                f"{count} times, expected exactly 1."
            )
        if only_tail:
            tail = tail.replace(old, new)
        else:
            head = head.replace(old, new)
        print(f"ok  {label}")

    patched = head + tail
    compile(patched, str(TARGET), "exec")  # syntax check before writing

    out = patched.replace("\n", "\r\n") if crlf else patched
    shutil.copy2(TARGET, BACKUP)
    TARGET.write_bytes(
        (b"\xef\xbb\xbf" if had_bom else b"") + out.encode("utf-8")
    )

    check = subprocess.run(
        [sys.executable, "-c",
         "from src.experiments import network_runner as r; "
         "print('STRATEGIES =', r.STRATEGIES); "
         "print('CVO_FAMILY =', r.CVO_FAMILY)"],
        capture_output=True, text=True,
    )
    if check.returncode != 0:
        shutil.copy2(BACKUP, TARGET)
        BACKUP.unlink()
        print(check.stderr)
        sys.exit("Import check failed; original file restored.")

    print(check.stdout.strip())
    diff = list(difflib.unified_diff(
        work.splitlines(), patched.splitlines(), lineterm="", n=0))
    added = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))
    print(f"\nPATCH APPLIED: +{added} / -{removed} lines")
    print(f"Backup of the original: {BACKUP}")
    print("Undo any time with: copy the .bak_before_regret file back over "
          "network_runner.py")


if __name__ == "__main__":
    main()