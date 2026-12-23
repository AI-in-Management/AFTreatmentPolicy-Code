"""Reproduce the AF manuscript revision from the repository root."""
import argparse
import importlib
import inspect
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "Code/analysis"
PREP = ROOT / "Code/preprocessing"
STEPS = ("prepare", "audit", "survival", "binary", "numbers", "figures")


def run(program, *args):
    cmd = [sys.executable, "-B", "-X", "utf8", "-u", str(program.relative_to(ROOT)), *map(str, args)]
    print("Running", *cmd[5:], flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def check_render(python):
    subprocess.run([python, "-c", "import pymupdf; print('PyMuPDF', pymupdf.VersionBind)"],
                   check=True, cwd=ROOT)


def test():
    """Run synthetic unit tests, including module-level tests and the R bridge."""
    sys.path[:0] = [str(ANALYSIS), str(ANALYSIS / "tests"), str(PREP / "tests")]
    suite = unittest.TestSuite()
    tests = [path for folder in (ANALYSIS, PREP) for path in (folder / "tests").glob("test_*.py")]
    for path in sorted(tests):
        module = importlib.import_module(path.stem)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
        for name, f in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("test_") and f.__module__ == module.__name__:
                suite.addTest(unittest.FunctionTestCase(f))
    if not suite.countTestCases():
        raise RuntimeError("Missing tests")
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("check", "reduce", *STEPS, "all"))
    parser.add_argument("--render-python", default=os.environ.get("AF_RENDER_PYTHON", sys.executable),
                        help="Python interpreter with PyMuPDF installed for the last layout pass")
    parser.add_argument("--artwork", type=Path, help="Optional directory with both Figure 2 PDFs")
    args = parser.parse_args()
    if args.artwork is not None:
        if args.step not in ("figures", "all"):
            parser.error("--artwork applies to figures and all")
        args.artwork = args.artwork.resolve()
    os.chdir(ROOT)
    os.environ.update(MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    if args.step == "check":
        test()
        check_render(args.render_python)
        return
    if args.step == "reduce":
        run(PREP / "store_data_subsets.py")
        return
    steps = STEPS if args.step == "all" else (args.step,)
    if "figures" in steps:
        check_render(args.render_python)
    for step in steps:
        if step == "prepare":
            run(PREP / "rebuild_manuscript_inputs.py")
        elif step == "audit":
            run(PREP / "rebuild_manuscript_inputs.py", "--verify-only")
            for site in ("miiv", "aumc", "finalize"):
                run(ANALYSIS / "legacy_cohort_counts.py", site, "tmp/cohort_audit")
        elif step == "survival":
            run(ANALYSIS / "main_cohort_survival.py", "all")
        elif step == "binary":
            run(ANALYSIS / "t_rank_r_outcome_paper.py")
        elif step == "numbers":
            run(ANALYSIS / "revision_numbers.py")
        elif step == "figures":
            artwork = ["--artwork", args.artwork] if args.artwork else []
            run(ANALYSIS / "revision/export_figures.py", "--render-python", args.render_python, *artwork)


if __name__ == "__main__":
    main()
