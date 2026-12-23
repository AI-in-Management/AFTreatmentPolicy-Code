"""Export revision figures 1–5 and S1–S13 after t_rank_r_outcome_paper.py.

Use the ten-seed panels, draw the four within-panel calibration quintile
plots and apply the manuscript layout to the analytical figures.
"""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from matplotlib import font_manager
from pypdf import PdfReader

from s13_calibration import render_calibration

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from paper_figure_registry import PAPER_FIGURES
from paper_seed_fits import cache_folder

ARCHIVE = (ROOT / "output/Amiodaron_T_Ranking_R_AIPW" /
           "Amiodaron_Alle_Abbildungen_T_Learner_R_AIPW.zip")
OUTPUT = ROOT / "output/revision"

# Retain the figure names used in the revision's LaTeX source.
PAIRED = "T-Learner_links-MIMIC-IV_rechts-AUMCdb"
POLICY = "T-Learner-Ranking_PS-Matching_Bootstrap-SD"
QUARTILES = "T-Learner-Ranking_R-Learner-Outcome_AIPW_95CI"
SUFFIX = {
    "03ab": PAIRED, "04ab": PAIRED, "05a": POLICY, "05b": QUARTILES,
    "S01ab": "R-Learner_Propensity-RF_links-MIMIC-IV_rechts-AUMCdb",
    "S02ab": PAIRED, "S03ab": PAIRED, "S04a": POLICY, "S04b": QUARTILES,
    "S05ab": PAIRED, "S06ab": PAIRED, "S07a": POLICY, "S07b": QUARTILES,
    "S08": "T-Learner_DR-Learner_CausalForestDML",
    "S09ab": "IPCW-T-Learner_links-MIMIC-IV-OOF_rechts-AUMCdb-extern",
    "S10": "IPCW-T-Learner_links-MIMIC-IV_rechts-AUMCdb",
    "S11a": "IPCW-T-Learner-Ranking_PS-Matching_Bootstrap-SD",
    "S11b": "IPCW-T-Learner-Ranking_R-Learner-Outcome_AIPW_conditional-95CI",
    "S12a": "T-Learner", "S12b": "T-Learner", "S12c": "T-Learner",
    "S13a": "R-Learner_Propensity-RF", "S13b": "R-Learner_Propensity-RF",
    "S13c": "T-Learner_Outcome-RF", "S13d": "T-Learner_Outcome-RF",
}


def layout_fonts():
    """Prefer the manuscript's Arial, with portable, metrically similar fallbacks."""
    families = ["Arial", "Liberation Sans", "DejaVu Sans"]
    return [font_manager.findfont(font_manager.FontProperties(family=families, weight=weight))
            for weight in ("normal", "bold")]


def export(args):
    if args.artwork is not None:
        for figure in PAPER_FIGURES:
            if figure.asset_type == "static_artwork" and not (args.artwork / figure.review_filename).is_file():
                raise FileNotFoundError(args.artwork / figure.review_filename)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as work:
        work = Path(work)
        source, dest = work / "plots", work / "Figures"
        source.mkdir()
        dest.mkdir()
        plots, targets = {}, []
        with ZipFile(args.analysis_zip) as bundle:
            for figure in PAPER_FIGURES:
                if figure.asset_type == "static_artwork" and args.artwork is None:
                    continue
                token = figure.review_filename.split("_")[1]
                section = "Supplementary" if token.startswith("S") else "Main"
                member = f"Amiodaron_Paper_Figures/10_Seeds/{section}/{figure.review_filename}"
                name = figure.review_filename
                if token in SUFFIX:
                    name = f"{Path(name).stem}__{SUFFIX[token]}.pdf"
                target = dest / name
                targets.append(target)
                if figure.asset_type == "static_artwork":
                    target.write_bytes((args.artwork / name).read_bytes())
                elif token == "01":
                    target.write_bytes(bundle.read(member))
                else:
                    plots[token] = source / name
                    if not token.startswith("S13"):
                        plots[token].write_bytes(bundle.read(member))

        summary = work / "S13_quintiles.csv"
        render_calibration(ROOT / "data/final/amio", args.r_fits or cache_folder("hemo"),
                           args.t_fits, plots, summary)
        subprocess.run([args.render_python, str(HERE / "vector_layout.py"),
                        str(source), str(dest), *layout_fonts()], check=True)
        expected = 26 if args.artwork is None else 28
        if len(targets) != expected or set(dest.glob("*.pdf")) != set(targets):
            raise ValueError("Unexpected revision figure list")
        archive = work / "Figures_1-5_S1-S13.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as out:
            for file in targets:
                if len(PdfReader(file).pages) != 1:
                    raise ValueError(f"Expected one page in {file.name}")
                out.write(file, "Figures/" + file.name)
        with ZipFile(archive) as check:
            if check.testzip() is not None or len(check.namelist()) != len(targets):
                raise ValueError("Revision figure archive failed the integrity check")
        (args.output / "Figures").mkdir(exist_ok=True)
        for file in [*targets, summary, archive]:
            file.replace(args.output / file.relative_to(work))
    print(f"Exported {expected} PDFs to {args.output / 'Figures'}")
    print(args.output / summary.name)
    print(args.output / archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-zip", type=Path, default=ARCHIVE,
                        help="Output of t_rank_r_outcome_paper.py")
    parser.add_argument("--artwork", type=Path,
                        help="Optional directory containing the two authored Figure 2 PDFs")
    parser.add_argument("--r-fits", type=Path, help="Override hemodynamic reference fit directory")
    parser.add_argument("--t-fits", type=Path, default=ROOT / "tmp/t_rank_r_outcome/hemo")
    parser.add_argument("--render-python", default=sys.executable,
                        help="Python interpreter with PyMuPDF installed for the vector layout")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = OUTPUT if args.artwork is None else OUTPUT.with_name("revision_with_artwork")
    export(args)
