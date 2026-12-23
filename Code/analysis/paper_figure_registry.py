"""Panel identifiers and filenames for the manuscript revision."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PaperFigure:
    paper_figure: str
    review_filename: str
    asset_type: str = "analytical"


PAPER_FIGURES = (
    PaperFigure("Figure 1", "Figure_01_cohort_flowchart.pdf", "flowchart"),
    PaperFigure("Figure 2", "Figure_02a_study_timeline.pdf", "static_artwork"),
    PaperFigure("Figure 2", "Figure_02b_causal_ml_workflow.pdf", "static_artwork"),
    PaperFigure("Figure 3", "Figure_03ab_hemodynamic_ite_distribution.pdf"),
    PaperFigure("Figure 4", "Figure_04ab_hemodynamic_shap.pdf"),
    PaperFigure("Figure 5", "Figure_05a_hemodynamic_policy_validation.pdf"),
    PaperFigure("Figure 5", "Figure_05b_hemodynamic_quartile_validation.pdf"),
    PaperFigure("Figure S1", "Figure_S01ab_propensity_overlap.pdf"),
    PaperFigure("Figure S2", "Figure_S02ab_rhythm_ite_distribution.pdf"),
    PaperFigure("Figure S3", "Figure_S03ab_rhythm_shap.pdf"),
    PaperFigure("Figure S4", "Figure_S04a_rhythm_policy_validation.pdf"),
    PaperFigure("Figure S4", "Figure_S04b_rhythm_quartile_validation.pdf"),
    PaperFigure("Figure S5", "Figure_S05ab_rate_ite_distribution.pdf"),
    PaperFigure("Figure S6", "Figure_S06ab_rate_shap.pdf"),
    PaperFigure("Figure S7", "Figure_S07a_rate_policy_validation.pdf"),
    PaperFigure("Figure S7", "Figure_S07b_rate_quartile_validation.pdf"),
    PaperFigure("Figure S8", "Figure_S08_ite_estimator_correlation.pdf"),
    PaperFigure("Figure S9", "Figure_S09ab_survival_ite_distribution.pdf"),
    PaperFigure("Figure S10", "Figure_S10_survival_feature_importance.pdf"),
    PaperFigure("Figure S11", "Figure_S11a_survival_policy_validation.pdf"),
    PaperFigure("Figure S11", "Figure_S11b_survival_quartile_validation.pdf"),
    PaperFigure("Figure S12", "Figure_S12a_random_treatment_refutation.pdf"),
    PaperFigure("Figure S12", "Figure_S12b_random_outcome_refutation.pdf"),
    PaperFigure("Figure S12", "Figure_S12c_random_covariate_refutation.pdf"),
    PaperFigure("Figure S13", "Figure_S13a_mimic_treatment_calibration.pdf"),
    PaperFigure("Figure S13", "Figure_S13b_aumc_treatment_calibration.pdf"),
    PaperFigure("Figure S13", "Figure_S13c_mimic_outcome_calibration.pdf"),
    PaperFigure("Figure S13", "Figure_S13d_aumc_outcome_calibration.pdf"),
)

if len({item.review_filename for item in PAPER_FIGURES}) != 28:
    raise RuntimeError("Expected 28 unique manuscript panel filenames.")
