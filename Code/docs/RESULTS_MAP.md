# Where the manuscript results come from

The revision uses the complete binary-outcome cohort for all four endpoints. The unit of analysis is an ICU stay. The allocation of stays to folds keeps each patient in one fold. The main cohort contains 1,318 MIMIC-IV stays from 1,287 patients and 395 AmsterdamUMCdb stays from 391 patients. Each cohort includes 80 treated stays.

Follow the [analysis instructions](../README.md) from the repository root. The paths in the source column below are relative to `Code/analysis/`. The final panels are in `output/revision/Figures/`. The numeric files listed below are in `output/revision_numbers/` unless a different directory is given. A percentage point is abbreviated as pp.

## Tables and numerical results

| Reported result | Source | Output and interpretation |
|---|---|---|
| Cohort size, treatment fractions and observed outcomes | `paper_export._cohort_macros` and `baseline_smd.cohort` | `cohort_summary.csv` counts patients and stays separately. |
| Table 1, patient characteristics | `revision_numbers.baseline_tables` | `table1.csv` gives counts and percentages or means and sample SDs by treatment and site. |
| Supplementary covariate list and missingness | `AF_analysis.ipynb` cohort preparation and `fold_safe_preprocessing.py` | `covariates_with_missing_values.csv` lists the 58 of 92 binary-model covariates with missing values. The manuscript groups variables into manually written categories. |
| Supplementary baseline comparison | `baseline_smd.py` | `baseline_smd_rows.tex` contains the ten table rows and a known-sex sensitivity row. The main percentage recorded as female uses every stay in the denominator. The inotrope indicator combines five rate variables. |
| Supplementary forest settings | `AF_analysis.ipynb` settings, `external_model_validation._parameters` and `estimator_comparison.py` | The random-search ranges and fixed model parameters are in the source. These are configuration tables in the paper. |
| Predicted effects, ranges, interquartile ranges and positive fractions | `t_figure_models.py`, `paper_seed_plots.variants`, `revision_numbers.distribution` | `effect_distributions.csv` reports binary effects in pp and survival effects in hours. It averages predictions across the ten seeds within each stay before summarizing. A positive effect is strictly greater than zero. |
| Overall hemodynamic ATE | `AF_analysis.ipynb` AIPW functions, `paper_export._ci_mean`, `revision_numbers.overall_ate` | `overall_ate.csv` reports pp and 95% percentile limits from 1,000 resamples of the retained stays with models held fixed. This separate tuned analysis uses one fit per fold, with five MIMIC-IV folds and two AUMCdb folds. The analysis uses MIMIC-IV scores within 0.05–0.95 propensity support and the full AUMCdb score vector. |
| Personalized rule versus practice and a same-rate random rule | `policy_rule.py`, `policy_aipw.summarize_aipw_policy` | `hemo_policy_values.csv` includes paired differences and patient-clustered normal intervals. Multiply the estimates and limits by 100 for pp. The random comparator uses the exact weighted mixture of treatment-arm scores at the achieved treatment fraction. |
| Supplementary patient subgroups | `revision_numbers.subgroup_table` | `ite_subgroups.csv` splits stays by positive versus nonpositive hemodynamic benefit. It uses two-sided pooled-variance t tests on available measurements and continuity-corrected chi-square tests for binary variables. |
| Shared predictors and correlations | `t_figure_models.effect_shap`, `paper_seed_plots.make_survival` and `revision_numbers.importance_comparison` | `*_importance.csv` and `importance_comparisons.csv`. Rank the full lists separately to count shared top-20 predictors. For Pearson correlations, align by feature name first. The comparison with survival uses AUMCdb and 70 shared features. |

### Regenerating numbers separately

The script `revision_numbers.py` produces the aggregate tables from the fitted models and study inputs. It includes a reconstruction of the manually formatted Table 1 and subgroup table. It also reports two-sided normal P values for the policy contrasts. For the predicted-effect summaries it applies the existing stay bootstrap in `paper_export.py`. The point estimates and intervals are computed from the available fits, without fitting to published values. The manuscript text and its LaTeX macro file are separate editorial artifacts.

Run these commands from the repository root. The first requires the prepared cohort tables. The second fits the separate overall ATE models. The third uses the completed binary and survival fits.

```text
python Code/analysis/revision_numbers.py --tables-only
python Code/analysis/revision_numbers.py --ate-only
python Code/analysis/revision_numbers.py --skip-ate
```

## Figures

| Figure | Source | Details |
|---|---|---|
| 1 | `legacy_cohort_counts.py`, `legacy_cohort_flow_counts.json`, `legacy_cohort_figure.py` | The eligibility audit checks stage counts, treatment and index times. The renderer verifies that the final stay membership matches the fit. |
| 2a, 2b | Optional `--artwork` directory | The study timeline and workflow are authored artwork. They are excluded from the default export. See the [illustration instructions](../README.md#optional-study-illustrations). |
| 3, S2, S5 | `t_figure_models.py`, `t_rank_r_outcome_paper.render_endpoint`, `paper_seed_plots.distributions` | Hemodynamic, rhythm and rate effect distributions. MIMIC-IV effects use held-out predictions. AUMCdb effects come from the full MIMIC-IV model. |
| 4, S3, S6 | `t_figure_models.effect_shap`, `paper_seed_plots.shap_figure` | The code subtracts treatment-arm TreeSHAP contributions from the full MIMIC-IV models using a shared background of 64 MIMIC-IV stays. It displays 220 sampled stays per cohort, with predictor order based on mean absolute contributions after averaging across seeds. |
| 5a, S4a, S7a | `current_policy_export.summarize_concordance` | `*_concordance.csv` gives observed outcomes after propensity matching. The rule is fixed before the 1,000 stay resamples. Whiskers represent one descriptive bootstrap SD. The reference line uses the full cohort. |
| 5b, S4b, S7b | `paper_seed_binary._evaluation`, `paper_seed_plots.quartiles`, `nature_r_quartile_plots._draw` | `*_quartiles.csv` uses MIMIC-IV T-learner rankings and AUMCdb cross-fitted R-learner outcome predictions with separate propensity models. Q1 has the lowest predicted benefit and Q4 the highest. The manuscript discusses Q4 through Q1. Multiply estimates and limits by 100 for pp. |
| S1 | `paper_seed_binary.py`, `t_rank_r_outcome_paper.render_endpoint` | The hemodynamic propensity forest supplies MIMIC-IV out-of-fold and AUMCdb transported scores. The validation step estimates a separate propensity model within AUMCdb. |
| S8 | `estimator_comparison.py`, `t_rank_r_outcome_paper.py` | `S08_pearson.csv` contains the pairwise correlations of AUMCdb mean predictions from the T-learner, DR-learner and causal forest. |
| S9–S11 | `main_cohort_survival.py`, `survival_rt_analysis.py`, `survival_censor_forest.R`, `paper_survival_overlap.py`, `paper_seed_plots.make_survival` | See `output/Amiodaron_Survival_Hauptkohorte/ten_seed_mean/` for the RMST benefit distribution, prediction sensitivity, concordance and quartiles. Positive benefit indicates less time to stabilization over 17 hours. S11a uses observed restoration. S11b uses the difference in restricted mean time in hours. The overlap audit flags raw-propensity sensitivity fits where the strict 5% rule fails. |
| S12a–c | `t_paper_refutations.py`, `paper_seed_plots.make_refutation` | Random treatment, random outcome and added independent Gaussian predictors. The implemented third perturbation appends a random matrix with the same shape as the predictor matrix. See `output/Amiodaron_T_Ranking_R_AIPW/10_Seeds/S12*_distribution.csv`. |
| S13a–d | `revision/s13_calibration.py` | Within each panel, divide ten-seed mean predictions into quintiles, hold the boundaries fixed and resample patients with their stays 1,000 times. See `output/revision/S13_quintiles.csv`. |

### Selecting the revision outputs

The first seed fixes the propensity support for binary validation. Where panel scales were shared with the first seed, `paper_seed_plots.save_ensemble` retains those limits and exports the ten-seed plot. The binary stage collects 22 panels. The final export in `revision/export_figures.py` computes the four S13 panels from prediction quintiles. Both Figure 2 illustrations can be supplied separately. `revision/vector_layout.py` applies the final layout. Use `Code/run_revision.py` for the complete sequence.
