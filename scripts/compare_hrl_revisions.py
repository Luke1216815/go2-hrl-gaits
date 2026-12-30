"""Does the Go2 hierarchy still do exactly what it did at the reference revision?

Runs the scenarios of tests/unit_tests/go2_osc_scenarios.py on MuJoCo CPU, on the
files of the reference revision and on the working tree, each in a fresh process,
and compares every recorded value. Values must be equal, not close. Both sides run
the working tree's scenarios. Remove this script when the refactor is finished.

    uv run scripts/compare_hrl_revisions.py                    # working tree
    uv run scripts/compare_hrl_revisions.py --twice            # reference with itself
    uv run scripts/compare_hrl_revisions.py --only replay      # some scenarios

Recordings go to logs/hrl_reference/. On a difference the exit code is 1 and the
report names the earliest one.
"""

import argparse
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "tests/unit_tests/go2_osc_scenarios.py"
OUT = ROOT / "logs/hrl_reference"
REFERENCE = "11003a92c5be"
NEEDED = ("gym", "learning", "scripts", "models", "resources/robots/go2")
PACKAGES = ("mujoco", "numpy", "tensordict", "torch")
# Proposed for single steps from the same state; the report counts what exceeds them.
ATOL, RTOL = 1e-6, 1e-5
TICKS = 100  # low-level steps per decision


def extract(revision):
    """The files of a revision, in logs/hrl_reference/<commit>/tree."""
    git = ["git", "-C", str(ROOT)]
    commit = subprocess.check_output([*git, "rev-parse", f"{revision}^{{commit}}"])
    commit = commit.decode().strip()[:12]
    tree = OUT / commit / "tree"
    if not tree.exists():
        partial = tree.with_name("partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        files = subprocess.check_output([*git, "archive", commit, *NEEDED])
        subprocess.run(["tar", "-x", "-C", str(partial)], input=files, check=True)
        partial.rename(tree)
    return commit, tree


def load_scenarios():
    spec = importlib.util.spec_from_file_location("scenarios", SCENARIOS)
    scenarios = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scenarios)
    return scenarios


def record(name, tree, path):
    """Run one scenario on a tree's files (called in a process of its own)."""
    with contextlib.redirect_stdout(io.StringIO()):
        scenarios = load_scenarios()
        import learning

        for module in (scenarios.gym, learning, scenarios.world):
            if Path(module.__file__).resolve().parents[1] != Path(tree).resolve():
                raise RuntimeError(f"{module.__file__} is not from {tree}")
        np.savez(path, **scenarios.run(name))


def record_all(names, tree, folder, workers):
    """Record scenarios in fresh processes, at most `workers` at a time."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    env = os.environ | {"PYTHONPATH": str(tree), "OMP_NUM_THREADS": "1"}

    def one(name):
        path = folder / f"{name.replace(':', '-')}.npz"
        command = [sys.executable, __file__, "--record", name, str(tree), str(path)]
        done = subprocess.run(command, env=env, cwd=tree, capture_output=True)
        if done.returncode:
            raise RuntimeError(f"{name} on {tree}\n{done.stderr.decode()}")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, names))


def moment(name, index):
    """Sort key of a value: when in the run it was recorded."""
    phase = name.split("/", 1)[0]
    if phase in ("setup", "warmup", "begin"):
        return ("setup", "warmup", "begin").index(phase) - 3, 0
    if phase == "after":
        return np.inf, 0
    first = int(index[0]) if index else 0
    return {
        "start": (first, 0),
        "tick": (first // TICKS, 1 + first % TICKS),
        "end": (first, 1 + TICKS),
    }[phase]


def differences(reference, candidate):
    """Every differing signal of two recordings, the earliest difference first."""
    found = []
    for order, name in enumerate(dict.fromkeys([*reference, *candidate])):
        if name not in reference or name not in candidate:
            side = "reference" if name in reference else "candidate"
            found.append(((-9, 0, order), f"{name}: only in the {side}"))
            continue
        a, b = reference[name], candidate[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            text = f"{name}: {a.dtype}{a.shape} became {b.dtype}{b.shape}"
            found.append(((-9, 1, order), text))
            continue
        same = a == b
        if a.dtype.kind == "f":
            same |= np.isnan(a) & np.isnan(b)
        if same.all():
            continue
        index = tuple(int(i) for i in np.argwhere(~same)[0])
        text = f"{name}{list(index)}: {a[index]} became {b[index]}"
        if a.dtype.kind == "f":
            x, y = a.astype(np.float64), b.astype(np.float64)
            error = np.where(same, 0.0, np.abs(x - y))
            outside = ~(error <= ATOL + RTOL * np.abs(x))
            text += f"; largest error {np.nanmax(error):.2g}"
            text += f", {outside.mean():.1%} outside the tolerances"
        found.append(((*moment(name, index), order), text))
    return [text for _, text in sorted(found)]


def manifest(tree):
    """What a recording depends on besides the code."""
    about = {name: importlib.metadata.version(name) for name in PACKAGES}
    about["python"] = sys.version.split()[0]
    about["scenarios"] = hashlib.sha256(SCENARIOS.read_bytes()).hexdigest()
    for path in sorted((tree / "models").rglob("*.pt")):
        name = str(path.relative_to(tree))
        about[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return about


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", default=REFERENCE, help="default: %(default)s")
    ap.add_argument("--twice", action="store_true", help="reference with itself")
    ap.add_argument(
        "--only", nargs="+", default=[""], help="scenario names, or their beginnings"
    )
    ap.add_argument("--workers", type=int, default=1, help="processes at a time")
    ap.add_argument("--record", nargs=3, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.record:
        return record(*args.record)

    names = [n for n in load_scenarios().SCENARIOS if n.startswith(tuple(args.only))]
    if not names:
        ap.error("no such scenario")
    commit, tree = extract(args.reference)
    label = "again" if args.twice else "working_tree"
    sides = {"reference": tree, label: tree if args.twice else ROOT}
    for side, files in sides.items():
        folder = OUT / commit / side
        record_all(names, files, folder, args.workers)
        (folder / "manifest.json").write_text(
            json.dumps(manifest(files), indent=2) + "\n"
        )

    folders = [OUT / commit / side for side in sides]
    a, b = (json.loads((f / "manifest.json").read_text()) for f in folders)
    changed = [key for key in a.keys() | b.keys() if a.get(key) != b.get(key)]
    if changed:
        print("not the same setup:", ", ".join(sorted(changed)))
    failed = bool(changed)
    for name in names:
        file = f"{name.replace(':', '-')}.npz"
        with np.load(folders[0] / file) as x, np.load(folders[1] / file) as y:
            found = differences(dict(x), dict(y))
            count = len(x.files)
        failed |= bool(found)
        if not found:
            print(f"{name:36s} identical ({count} signals)")
            continue
        print(f"{name:36s} {len(found)} of {count} signals differ, first:")
        for line in found[:5]:
            print(f"    {line}")
        print(f"    replay: uv run scripts/{Path(__file__).name} --only {name}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
