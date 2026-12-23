import numpy as np
import pandas as pd

import load_concepts


SURVIVAL_HORIZON_HOURS = 17.0
HEMODYNAMIC_MAP_THRESHOLD = 80.0
SURVIVAL_BOUNDARY_ATOL = 1e-9


def _hemodynamic_map_stability_mask(map_values, map_baseline,
                                    map_threshold=HEMODYNAMIC_MAP_THRESHOLD):
    """Paper definition: MAP >= 80 mmHg or strictly higher than baseline."""
    return (map_values >= map_threshold) | (map_values > map_baseline)


def _at_least_two_thirds(fraction):
    """Apply the manuscript's inclusive 'at least two thirds' outcome rule."""
    return fraction >= (2 / 3)


def find_sinus_rhythm(x, sr_names):
    try:
        for ry in x:
            if ry not in sr_names:
                return False
        else:
            return True
    except:
        return False

def _coerce_hr_value(x):
    """Normalize scalar or nested heart-rate measurements to one numeric value."""
    if isinstance(x, (list, tuple, np.ndarray)):
        arr = np.array(x, dtype=object).ravel()
        flat = []
        for value in arr:
            if isinstance(value, (list, tuple, np.ndarray)):
                flat.extend(list(np.array(value, dtype=object).ravel()))
            else:
                flat.append(value)
        values = pd.to_numeric(pd.Series(flat), errors='coerce')
        return float(values.mean()) if values.notna().any() else np.nan
    return x


def _build_survival_endpoint(observations, event_mask, follow_up, time_col, event_col):
    """Return one absolute event/censoring time and event flag for every eligible stay."""
    event_mask = pd.Series(event_mask, index=observations.index).fillna(False).astype(bool)
    event_rows = observations.loc[event_mask].reset_index()
    if event_rows.empty:
        first_event = pd.Series(dtype=float, index=pd.Index([], name='stay_id'))
    else:
        first_event = event_rows.groupby('stay_id')['time'].min()

    endpoint = pd.DataFrame(index=follow_up.index.copy())
    endpoint[time_col] = first_event.reindex(endpoint.index)
    endpoint[event_col] = endpoint[time_col].notna().astype(int)
    endpoint[time_col] = endpoint[time_col].fillna(follow_up['survival_censor_abs'])
    return endpoint[[time_col, event_col]]


def _strictly_after_survival_boundary(relative_time, boundary):
    """Apply a strict lower bound while treating floating-point noise as equality."""
    relative_time = np.asarray(relative_time, dtype=float)
    return ((relative_time > boundary)
            & ~np.isclose(relative_time, boundary, atol=SURVIVAL_BOUNDARY_ATOL, rtol=0.0))


def _survival_censor_mask(measurement_time, ref_time, censor_time):
    """Select observations at or before the inclusive relative censoring time."""
    relative_time = (np.asarray(measurement_time, dtype=float)
                     - np.asarray(ref_time, dtype=float))
    relative_censor = (np.asarray(censor_time, dtype=float)
                       - np.asarray(ref_time, dtype=float))
    return ((relative_time < relative_censor)
            | np.isclose(relative_time, relative_censor,
                         atol=SURVIVAL_BOUNDARY_ATOL, rtol=0.0))


def _survival_event_window(measurement_time, ref_time, censor_time, treatment_offset):
    """Return the strict (treatment window, censoring time] event window."""
    relative_time = (np.asarray(measurement_time, dtype=float)
                     - np.asarray(ref_time, dtype=float))
    return (_strictly_after_survival_boundary(relative_time, treatment_offset)
            & _survival_censor_mask(measurement_time, ref_time, censor_time))


def _validated_survival_duration(duration, outcome):
    """Snap floating-point noise at 0/17 h, then enforce the strict horizon."""
    duration = duration.astype(float).copy()
    near_zero = np.isclose(duration, 0.0, atol=SURVIVAL_BOUNDARY_ATOL, rtol=0.0)
    near_horizon = np.isclose(duration, SURVIVAL_HORIZON_HOURS,
                              atol=SURVIVAL_BOUNDARY_ATOL, rtol=0.0)
    duration.loc[near_zero] = 0.0
    duration.loc[near_horizon] = SURVIVAL_HORIZON_HOURS

    invalid = (~np.isfinite(duration)
               | (duration < 0.0)
               | (duration > SURVIVAL_HORIZON_HOURS))
    if invalid.any():
        if isinstance(duration.index, pd.MultiIndex) and 'stay_id' in duration.index.names:
            invalid_ids = duration.index.get_level_values('stay_id')[invalid].tolist()[:10]
        else:
            invalid_ids = duration.index[invalid].tolist()[:10]
        raise ValueError(f'Invalid {outcome} survival duration for ICU stays: {invalid_ids}')
    return duration


def hemo_stability(df_hemo, treatment_offset, inotropes, sr_names,
                   map_threshold=HEMODYNAMIC_MAP_THRESHOLD,
                   strict_after_treatment=False, allow_partial_heart_measurements=False):
    """
    Function to determine whether a patient is hemodynamically stable.
    """
    df_hemo = df_hemo.copy()
    df_hemo['hry'] = df_hemo['hry'].groupby(axis=0, level='stay_id').ffill()
    df_hemo['hr'] = df_hemo['hr'].groupby(axis=0, level='stay_id').ffill()
    df_hemo['outcome_frame'] = False
    if strict_after_treatment:
        relative_time = (df_hemo.index.get_level_values('time').to_numpy(dtype=float)
                         - df_hemo['hemo_time'].to_numpy(dtype=float))
        outcome_frame = _strictly_after_survival_boundary(relative_time, treatment_offset)
    else:
        outcome_frame = (df_hemo.index.get_level_values('time')
                         >= df_hemo['hemo_time'] + treatment_offset)
    df_hemo.loc[df_hemo[outcome_frame].index, 'outcome_frame'] = True
    for inotrope in inotropes:
        df_hemo[inotrope + '_start'] = df_hemo.apply(lambda x: x.name[1] if ~np.isnan(x[inotrope]) else np.nan,
                                                     axis=1).dropna()
        df_hemo[inotrope + '_duration_time'] = df_hemo[inotrope + '_duration'].groupby(axis=0,
                                                                                       level='stay_id').ffill()
        df_hemo[inotrope + '_start'] = df_hemo[inotrope + '_start'].groupby(axis=0, level='stay_id').ffill()
        df_hemo_inotrope_sub = df_hemo[
            df_hemo.index.get_level_values('time') < df_hemo[inotrope + '_start'] + df_hemo[
                inotrope + '_duration_time']].copy()
        df_hemo_inotrope_sub[inotrope + '_ffill'] = df_hemo_inotrope_sub[inotrope].groupby(axis=0,
                                                                                           level='stay_id').ffill()
        df_hemo = df_hemo.join(df_hemo_inotrope_sub[[inotrope + '_ffill']])
        df_hemo = df_hemo.drop([inotrope, inotrope + '_start', inotrope + '_duration_time'], axis=1)
        df_hemo = df_hemo.rename({inotrope + '_ffill': inotrope}, axis=1)
    inotropes_duration = [i + '_duration' for i in inotropes]
    df_hemo = df_hemo[df_hemo['outcome_frame']].drop(np.append(inotropes_duration, ['hemo_time', 'outcome_frame']),
                                                     axis=1).dropna(subset='map').copy()
    df_hemo['hemo_stable_map'] = _hemodynamic_map_stability_mask(
        df_hemo['map'], df_hemo['map_baseline'], map_threshold
    )
    df_hemo['hemo_stable_hry'] = df_hemo['hry'].apply(find_sinus_rhythm, sr_names=sr_names)
    df_hemo['hemo_stable_hr'] = df_hemo['hr'] < 110
    df_hemo['hemo_stable_heart'] = df_hemo['hemo_stable_hry'] | df_hemo['hemo_stable_hr']
    df_hemo = df_hemo.drop(['hemo_stable_hry', 'hemo_stable_hr'], axis=1)
    for inotrope in inotropes:
        hemo_stable_1 = df_hemo[inotrope] <= df_hemo[inotrope + '_baseline']
        hemo_stable_1 = hemo_stable_1[~hemo_stable_1.index.duplicated()]
        hemo_stable_2 = df_hemo[inotrope].isna()
        hemo_stable_2 = hemo_stable_2[~hemo_stable_2.index.duplicated()]
        df_hemo['hemo_stable_' + inotrope] = hemo_stable_1.to_frame().join(hemo_stable_2).any(axis=1)
    hemo_stable_columns = [i for i in df_hemo.columns if 'hemo_stable_' in i]
    df_hemo['hemo_stable'] = df_hemo[hemo_stable_columns].all(axis=1)

    # Survival can use either a rhythm or a rate measurement. Other modes retain
    # the historical requirement that both measurements are present.
    if allow_partial_heart_measurements:
        missing_heart = df_hemo['hry'].isna() & df_hemo['hr'].isna()
    else:
        missing_heart = df_hemo['hry'].isna() | df_hemo['hr'].isna()
    df_hemo.loc[df_hemo[missing_heart].index, 'hemo_stable'] = np.nan

    return df_hemo

def get_outcomes(df,
                 df_final,
                 source,
                 time_tolerance_death,
                 control_type,
                 treatment_offset,
                 time_tolerance,
                 excl_pacemaker,
                 hr_eval_offset,
                 hr_time_span_outcome,
                 hr_threshold,
                 hr_std_threshold,
                 hr_los_time_span,
                 verbose,
                 ref_col='treat_time'):
    """
    Calculates the following four outcomes from df:
    ICU mortality;
    ICU length of stay;
    Rhythm control 24 hours after NOAF defined whether sinus ryhthm is present or not;
    Rate control 24 hours after NOAF defined by heart rate larger or smaller than 100 bpm.
    Args:
        df: Dataframe containing time of death, heart rate, heart rhythm, and length of stay.
        df_final: Dataframe with selected NOAF patients.
        source: Source of data.
        time_tolerance_death: Time after ICU discharge (last heart rate measurement) to be considered as ICU mortality.
        control_type: Defines how rate/rhythm control are evaluated, either 'nearest', which uses closest measurement
          to hr_eval_offset, or 'span', which uses all measurements within hr_eval_offset + hr_time_span_outcome.
        treatment_offset: Time horizon for treatment group determination.
        time_tolerance: Time frame before/after 24 hours after NOAF onset, where heart rate and heart rhythm
          measurements are considered for rate/rhythm control for 'nearest' control_type.
        hr_eval_offset: Offset after treatment initiation after which rate/rhythm control are evaluated.
        hr_time_span_outcome: Time span after/before hr_eval_offset, where heart rate and heart rhythm measurements are
         used.
        hr_threshold: Threshold for heart rate to define rate control.
        hr_std_threshold: Threshold for standard deviation of heart rate to define rate control.
        hr_los_time_span: Time span before hr_eval_offset, where heart rate and heart rhythm measurements are used when
          patient gets discharged before hr_eval_offset.
        verbose: Prints exclusion criteria numbers.
        ref_col: Reference column to which the outcomes are related, either 'treat_time' or 'noaf_time'.
    Returns:
        Dataframe with the four outcomes for each patient, where patients for whom a outcome could not be calculated
        are already dropped.
    """
    df_all = df.copy()
    if verbose:
        old_len = len(df_final)
    ref_times = df_final[[ref_col, 'los']].copy()
    survival_follow_up = None
    if control_type == 'survival':
        # Survival includes every baseline-eligible stay. Lack of a post-window
        # measurement is censoring, not an exclusion criterion.
        if isinstance(ref_times.index, pd.MultiIndex):
            survival_follow_up = ref_times.groupby(level='stay_id').first()
        else:
            survival_follow_up = ref_times.copy()
        survival_follow_up.index.name = 'stay_id'
        survival_follow_up['survival_censor_abs'] = np.minimum(
            survival_follow_up['los'],
            survival_follow_up[ref_col] + SURVIVAL_HORIZON_HOURS
        )
        invalid_follow_up = (survival_follow_up['survival_censor_abs']
                             < survival_follow_up[ref_col])
        if invalid_follow_up.any():
            invalid_ids = survival_follow_up.index[invalid_follow_up].tolist()[:10]
            raise ValueError(f'Negative survival follow-up for ICU stays: {invalid_ids}')
    df = df.loc[ref_times.index, ['death', 'hr', 'hry', 'los', 'na']].copy()
    df_copy = df.reset_index().sort_values('time').copy()
    df_copy['time_meas'] = df_copy['time'].copy()

    # Join df_final with death data. The historical partial-MultiIndex join can
    # silently remove stays that have no row at time zero, so survival builds an
    # explicit time-zero index for every eligible stay.
    if control_type == 'survival':
        time_zero = df.index.get_level_values('time') == 0
        death_at_zero = df.loc[time_zero, 'death'].groupby(level='stay_id').first()
        df_final = df_final.copy()
        df_final['death'] = death_at_zero.reindex(df_final.index)
        df_final.index = pd.MultiIndex.from_arrays(
            [df_final.index, np.zeros(len(df_final), dtype=int)],
            names=['stay_id', 'time']
        )
    else:
        df_final = df_final.join(df.loc[pd.IndexSlice[:, 0], 'death'], how='left')

    # Init dataframe with times hr_eval_offset hours after treatment initiation
    ref_times_plus = ref_times.reset_index().sort_values(ref_col)
    ref_times_plus['ref_time_plus'] = ref_times_plus[ref_col] + hr_eval_offset

    # Find stay_ids for which both outcomes are measured hr_eval_offset hours after treatment initation
    # with a tolerance of +- time_tolerance (control_type=nearest)
    # or within hr_eval_offset + hr_time_span_outcome (control_type=span)
    # or apply survival approach
    ids_dict = {}
    df_dict = {}
    for outcome in ['hry', 'hr', 'na']:
        if control_type == 'nearest':
            # Merge outcomes data with 24 hours after ref_col data
            df_sub = pd.merge_asof(ref_times_plus,
                                   df_copy[['stay_id', 'time', 'time_meas', outcome]].dropna(),
                                   right_on='time', left_on='ref_time_plus', by='stay_id',
                                   tolerance=time_tolerance,
                                   direction='nearest', allow_exact_matches=True)
            # Add final measurement of outcome for patients where treatment was initiated less than 24 hours before ICU
            # discharge and where outcome data is still missing
            df_sub.loc[(df_sub['ref_time_plus'] > df_sub['los']) &
                       (df_sub[outcome].isna()), outcome] = \
                list(df_copy.groupby('stay_id')[outcome].last().loc[df_sub[(df_sub['ref_time_plus']
                                                                            > df_sub['los']) &
                                                                           (df_sub[outcome].isna())]['stay_id']])
            df_sub = df_sub.set_index(['stay_id', 'time_meas']).sort_index()
            # Drop those who have no measured outcome within +- time_tolerance
            df_sub = df_sub[[outcome]].dropna()
        elif control_type == 'span' or control_type == 'first':
            df1 = df.join(df_final[[ref_col]].droplevel(1)).reset_index().set_index('stay_id')
            # Evaluate for patients where data is available inbetween hr_eval_offset
            # and hr_eval_offset+hr_time_span_outcome
            df_sub = df1[(df1['time'] >= df1[ref_col] + hr_eval_offset) &
                         (df1['time'] <= df1[ref_col] + hr_eval_offset + hr_time_span_outcome) &
                         (df1['los'] >= df1[ref_col] + hr_eval_offset)][[outcome]].dropna().copy()
            if outcome == 'hr':
                if control_type == 'span':
                    df_sub = df_sub.groupby(axis=0, level='stay_id').agg(['mean', 'std'])
                elif control_type == 'first':
                    df_sub = df_sub.groupby(axis=0, level='stay_id').first()
            # Add patients that were discharged before hr_eval_offset but were still alive
            # ids_dis = df_final[df_final['los'] < df_final['treat_time'] +
            #                   hr_eval_offset].index.get_level_values('stay_id')
            # df_sub1 = df1.loc[ids_dis][['time', 'los', outcome]].dropna().copy()
            # df_sub1 = df_sub1[df_sub1['time'] >= df_sub1['los'] - hr_los_time_span][[outcome]]
            # if outcome == 'hr':
            #    df_sub1 = df_sub1.groupby(axis=0, level='stay_id').agg(['mean', 'std'])
        elif control_type == 'survival':
            df1 = df.join(survival_follow_up[[ref_col, 'survival_censor_abs']], how='left')
            measurement_time = df1.index.get_level_values('time')
            in_event_window = _survival_event_window(
                measurement_time, df1[ref_col], df1['survival_censor_abs'], treatment_offset
            )
            df_sub = df1.loc[in_event_window, [outcome]].dropna().copy()
        elif control_type == 'any' or control_type == 'all' or control_type == 'percentage':
            df1 = df.join(df_final[[ref_col]])
            df1[ref_col] = df1[ref_col].groupby(axis=0, level='stay_id').ffill()
            # Add data after ref_col onset
            df_sub = df1[(df1.index.get_level_values('time') > df1[ref_col] + treatment_offset)
                         & (df1.index.get_level_values('time') <= df1[ref_col]
                            + hr_eval_offset)][[outcome]].dropna().copy()
        else:
            raise ValueError(f'Unknown control_type: {control_type}')

        # Add merged data to df_dict
        df_dict[outcome] = df_sub
        # Add available stay_ids to ids_dict
        ids_dict[outcome] = list((df_sub.index.get_level_values('stay_id').unique()))

    if control_type == 'survival':
        final_ids = survival_follow_up.index.tolist()
        for outcome in ['hry', 'hr']:
            stay_mask = df_dict[outcome].index.get_level_values('stay_id').isin(final_ids)
            df_dict[outcome] = df_dict[outcome].loc[stay_mask]
    else:
        # Non-survival outcomes retain the historical complete-measurement cohort.
        final_ids = [i for i in ids_dict['hry'] if i in ids_dict['hr']]
        for outcome in ['hry', 'hr']:
            df_dict[outcome] = df_dict[outcome].loc[final_ids]

    # Add data of final_ids for hemo_control outcome
    inotropes = ['norepi', 'epi', 'dobu', 'dopa', 'milri']
    duration_cols = [i + '_duration' for i in inotropes]
    baselines = [i + '_baseline' for i in inotropes] + ['map_baseline']
    hemo_mask = df_all.index.get_level_values('stay_id').isin(final_ids)
    df_hemo = df_all.loc[hemo_mask, np.append(np.append(['map', 'hry', 'hr'], inotropes), duration_cols)].dropna(
        how='all').copy()
    if control_type == 'survival':
        df_hemo = df_hemo.join(survival_follow_up[[ref_col, 'survival_censor_abs']], how='left')
        before_censor = _survival_censor_mask(
            df_hemo.index.get_level_values('time'), df_hemo[ref_col], df_hemo['survival_censor_abs']
        )
        df_hemo = df_hemo.loc[before_censor].drop(columns='survival_censor_abs')
    else:
        df_hemo = df_hemo.join(df_final[['hemo_time']].droplevel(1), how='left')
        df_hemo = df_hemo[df_hemo.index.get_level_values('time') <= df_hemo['hemo_time'] + hr_eval_offset].copy()
    df_dict['hemo'] = df_hemo.join(df_final[baselines].droplevel(1))

    # Define 30-day and 1-year mortality after treatment initiation
    if source == 'miiv':
        death_1year = load_concepts.load_concept('miiv', concepts='death_1year', verbose=False)
        df_final = df_final.join(death_1year, how='left')
        df_final['death_30day'] = (df_final['death_1year'] <= df_final[ref_col] + 30 * 24).astype(int)
        df_final['death_1year'] = (df_final['death_1year'] <= df_final[ref_col] + 365 * 24).astype(int)
    else:
        df_final['death_30day'] = (df_final['death'] <= df_final[ref_col] + 30 * 24).astype(int)
        df_final['death_1year'] = (df_final['death'] <= df_final[ref_col] + 365 * 24).astype(int)

    # Define ICU mortality
    df_final['death_icu'] = (df_final['death'] <= df_final['los'] + time_tolerance_death).astype(int)

    # Define rhythm control variables
    if source == 'miiv':
        sr_names = ['SR (Sinus Rhythm)', 'ST (Sinus Tachycardia) ', 'SB (Sinus Bradycardia)']
        sr_names_paced = ['SR (Sinus Rhythm)', 'ST (Sinus Tachycardia) ', 'SB (Sinus Bradycardia)',
                          'A Paced', 'V Paced', 'AV Paced', 'WAP (Wandering atrial pacemaker)']
    elif source == 'aumc':
        sr_names = ['NSR', 'Sinus Tac', 'Sinus bra']
        sr_names_paced = ['NSR', 'Sinus Tac', 'Sinus bra', 'P.M-ritme']
    else:
        raise ValueError('Unknown source:', source)

    # Add rhythm and rate control to outcomes dataframe
    if control_type == 'nearest':
        if not excl_pacemaker:
            # Find patients with paced rhythms
            ids_paced = find_patients_with_paced_rhythms(df, df_final, final_ids, source)
            df_paced = df_dict['hry'].loc[ids_paced]
            df_non_paced = df_dict['hry'].drop(ids_paced)
            rhythm_control_paced = df_paced['hry'].apply(find_sinus_rhythm,
                                                         sr_names=sr_names_paced).astype(int).droplevel(1)
            rhythm_control_non_paced = df_non_paced['hry'].apply(find_sinus_rhythm,
                                                                 sr_names=sr_names_paced).astype(int).droplevel(1)
            rhythm_control = pd.concat([rhythm_control_paced, rhythm_control_non_paced])
        else:
            rhythm_control = df_dict['hry']['hry'].apply(find_sinus_rhythm,
                                                         sr_names=sr_names).astype(int).droplevel(1)
        rate_control = (df_dict['hr'] <= hr_threshold).astype(int).droplevel(1)
    elif control_type == 'span':
        if not excl_pacemaker:
            # Find patients with paced rhythms
            ids_paced = find_patients_with_paced_rhythms(df, df_final, final_ids, source)
            df_paced = df_dict['hry'].loc[ids_paced]
            df_non_paced = df_dict['hry'].drop(ids_paced)
            rhythm_control_paced = (df_paced['hry'].apply(find_sinus_rhythm,
                                                           sr_names=sr_names_paced)).groupby(axis=0,
                                                           level='stay_id').all().astype(int)
            rhythm_control_non_paced = (df_non_paced['hry'].apply(find_sinus_rhythm,
                                                                   sr_names=sr_names_paced)).groupby(axis=0,
                                                                   level='stay_id').all().astype(int)
            rhythm_control = pd.concat([rhythm_control_paced, rhythm_control_non_paced])
        else:
            rhythm_control = (df_dict['hry']['hry'].apply(find_sinus_rhythm,
                                                           sr_names=sr_names)).groupby(axis=0,
                                                                                    level='stay_id').all().astype(int)

        rate_control = ((df_dict['hr'][('hr', 'mean')] < hr_threshold) &
                        (df_dict['hr'][('hr',  'std')] < hr_std_threshold)).astype(int)
        rate_control.name = 'hr'
    elif control_type == 'first':
        if excl_pacemaker:
            rhythm_control = df_dict['hry']['hry'].groupby(axis=0, level='stay_id').first().apply(find_sinus_rhythm,
                                                           sr_names=sr_names).astype(int)
        else:
            raise NotImplementedError('For control_type "first" not excluding patients with pacemakers is not '
                                      'yet implemented.')

        rate_control = (df_dict['hr']['hr'] < hr_threshold).astype(int)
        rate_control.name = 'hr'
    elif control_type == 'survival':
        ### Rhythm control
        if excl_pacemaker:
            rhythm_event = df_dict['hry']['hry'].apply(find_sinus_rhythm, sr_names=sr_names)
            rhythm_control = _build_survival_endpoint(
                df_dict['hry'], rhythm_event, survival_follow_up,
                'time_to_event_hry', 'event_hry'
            )
        else:
            raise NotImplementedError('For control_type "survival" not excluding patients with pacemakers is not '
                                      'yet implemented.')
        ### Rate control
        hr_values = pd.to_numeric(df_dict['hr']['hr'].apply(_coerce_hr_value), errors='coerce')
        rate_control = _build_survival_endpoint(
            df_dict['hr'], hr_values < hr_threshold, survival_follow_up,
            'time_to_event_hr', 'event_hr'
        )
        ### Hemo control
        df_hemo = df_dict['hemo'].copy()
        df_hemo = df_hemo[~df_hemo.index.duplicated()]
        df_hemo = hemo_stability(
            df_hemo, treatment_offset, inotropes, sr_names,
            map_threshold=HEMODYNAMIC_MAP_THRESHOLD,
            strict_after_treatment=True,
            allow_partial_heart_measurements=True
        )
        hemo_control = _build_survival_endpoint(
            df_hemo, df_hemo['hemo_stable'], survival_follow_up,
            'time_to_event_hemo', 'event_hemo'
        )
    elif control_type == 'any':
        if excl_pacemaker:
            rhythm_control = (df_dict['hry']['hry'].apply(find_sinus_rhythm, sr_names=sr_names)).groupby(axis=0,
                                                                                    level='stay_id').any().astype(int)
        else:
            raise NotImplementedError('For control_type "any" not excluding patients with pacemakers is not '
                                      'yet implemented.')
        rate_control = (df_dict['hr'] < hr_threshold).groupby(axis=0, level='stay_id').any().astype(int)
    elif control_type == 'all':
        ### Rhythm control
        if excl_pacemaker:
            df_hry = df_dict['hry'].copy()
            df_hry = df_hry.join(df_final[['hemo_time']].droplevel(1), how='left')
            df_hry['max_time'] = df_hry['hemo_time'] + hr_eval_offset
            df_hry = df_hry.join(df[['los']], how='left')
            df_hry.loc[df_hry[df_hry['max_time'] > df_hry['los']].index, 'max_time'] = df_hry[df_hry['max_time'] >
                                                                                              df_hry['los']]['los']
            df_hry = df_hry[(df_hry.index.get_level_values('time') > df_hry['hemo_time'] + treatment_offset)
                            & (df_hry.index.get_level_values('time') >= df_hry['max_time'] - hr_time_span_outcome)].copy()
            rhythm_control = df_hry['hry'].apply(find_sinus_rhythm, sr_names=sr_names).groupby(axis=0,
                                                                                    level='stay_id').all().astype(int)
            rhythm_control.name = 'hry'
            rhythm_control.index.name = 'stay_id'
        else:
            raise NotImplementedError('For control_type "any" not excluding patients with pacemakers is not '
                                      'yet implemented.')

        ### Rate control
        df_hr = df_dict['hr'].copy()
        df_hr = df_hr.join(df_final[['hemo_time']].droplevel(1), how='left')
        df_hr['max_time'] = df_hr['hemo_time'] + hr_eval_offset
        df_hr = df_hr.join(df[['los']], how='left')
        df_hr.loc[df_hr[df_hr['max_time'] > df_hr['los']].index, 'max_time'] = df_hr[df_hr['max_time'] >
                                                                                          df_hr['los']]['los']
        df_hr = df_hr[(df_hr.index.get_level_values('time') > df_hr['hemo_time'] + treatment_offset)
                        & (df_hr.index.get_level_values('time') >= df_hr['max_time'] - hr_time_span_outcome)].copy()
        rate_control = (df_hr['hr'] <= hr_threshold).groupby(axis=0, level='stay_id').all().astype(int)
        rate_control.name = 'hr'
        rate_control.index.name = 'stay_id'
        ### Hemo control
        df_hemo = df_dict['hemo'].copy()
        df_hemo['max_time'] = df_hemo['hemo_time'] + hr_eval_offset
        df_hemo_map = df_hemo[(df_hemo.index.get_level_values('time') > df_hemo['hemo_time'] + treatment_offset)
                              & (df_hemo.index.get_level_values('time') >= df_hemo['max_time'] - hr_time_span_outcome)].copy()
        df_hemo_map_eval = (df_hemo_map['map'] >= HEMODYNAMIC_MAP_THRESHOLD).groupby(
            axis=0, level='stay_id'
        ).all()
        df_hemo_ino = df_hemo[(df_hemo.index.get_level_values('time')
                               <= df_hemo['hemo_time'] + hr_eval_offset)][
            np.append(duration_cols, ['hemo_time', 'max_time'])].dropna(
            subset=duration_cols, how='all').copy()
        df_hemo_ino_eval = ~df_hemo_ino[duration_cols].add(df_hemo_ino.index.get_level_values('time'), axis=0).apply(
            lambda x: x >= (df_hemo_ino['max_time'] - hr_time_span_outcome), axis=0).any(axis=1).groupby(axis=0,
                                                                                                 level='stay_id').any()
        df_hemo_eval = df_hemo_map_eval.to_frame().join(df_hemo_ino_eval.to_frame())
        df_hemo_eval = df_hemo_eval.fillna(True)
        hemo_control = df_hemo_eval.all(axis=1).astype(int)
        hemo_control.name = 'hemo_control'
        hemo_control.index.name = 'stay_id'
        hemo_control = hemo_control[['time']]
    elif control_type == 'percentage':
        ### Rate control
        df_hr = df_dict['hr'][['hr']].dropna().copy()
        df_hr['rate_control'] = df_hr['hr'] < hr_threshold
        df_hr['time_diff'] = df_hr.index.get_level_values('time')
        df_hr['time_diff'] = df_hr['time_diff'].groupby(axis=0, level='stay_id').diff()
        df_hr['time_diff'] = df_hr['time_diff'].shift(-1)
        df_hr['time_rate_control'] = df_hr['time_diff'] * df_hr['rate_control']
        df_hr_percentage = df_hr['time_rate_control'].groupby(axis=0, level='stay_id').sum().to_frame()
        df_hr_percentage['time_total'] = df_hr.reset_index().groupby('stay_id')['time'].max() - \
                                         df_hr.reset_index().groupby('stay_id')['time'].min()
        df_hr_percentage['percentage'] = df_hr_percentage['time_rate_control'] / df_hr_percentage['time_total']
        rate_control = _at_least_two_thirds(df_hr_percentage['percentage']).astype(int)
        rate_control.name = 'rate_control'
        rate_control.index.name = 'stay_id'
        ### Rhythm control
        df_hry = df_dict['hry'][['hry']].dropna().copy()
        df_hry['rhythm_control'] = df_hry['hry'].apply(find_sinus_rhythm, sr_names=sr_names)
        df_hry['time_diff'] = df_hry.index.get_level_values('time')
        df_hry['time_diff'] = df_hry['time_diff'].groupby(axis=0, level='stay_id').diff()
        df_hry['time_diff'] = df_hry['time_diff'].shift(-1)
        df_hry['time_rhythm_control'] = df_hry['time_diff'] * df_hry['rhythm_control']
        df_hry_percentage = df_hry['time_rhythm_control'].groupby(axis=0, level='stay_id').sum().to_frame()
        df_hry_percentage['time_total'] = df_hry.reset_index().groupby('stay_id')['time'].max() - \
                                           df_hry.reset_index().groupby('stay_id')['time'].min()
        df_hry_percentage['percentage'] = df_hry_percentage['time_rhythm_control'] / df_hry_percentage['time_total']
        rhythm_control = _at_least_two_thirds(df_hry_percentage['percentage']).astype(int)
        rhythm_control.name = 'rhythm_control'
        rhythm_control.index.name = 'stay_id'
        ### Hemo control
        df_hemo = df_dict['hemo'].copy()
        df_hemo = df_hemo[~df_hemo.index.duplicated()].copy()
        df_hemo = hemo_stability(df_hemo, treatment_offset, inotropes, sr_names)
        df_hemo['time_diff'] = df_hemo.index.get_level_values('time')
        df_hemo['time_diff'] = df_hemo['time_diff'].groupby(axis=0, level='stay_id').diff()
        df_hemo['time_diff'] = df_hemo['time_diff'].shift(-1)
        df_hemo['time_hemo_stable'] = df_hemo['time_diff'] * df_hemo['hemo_stable']
        df_hemo_percentage = df_hemo['time_hemo_stable'].groupby(axis=0, level='stay_id').sum().to_frame()
        df_hemo_percentage['time_total'] = df_hemo.reset_index().groupby('stay_id')['time'].max() - \
                                           df_hemo.reset_index().groupby('stay_id')['time'].min()
        df_hemo_percentage.loc[df_hemo_percentage['time_total'] == 0, 'time_total'] = 0.1
        df_hemo_percentage['percentage'] = df_hemo_percentage['time_hemo_stable'] / df_hemo_percentage['time_total']
        hemo_control = _at_least_two_thirds(df_hemo_percentage['percentage']).astype(int)
        hemo_control.name = 'hemo_control'
        hemo_control.index.name = 'stay_id'
        ### Sodium as negative control outcome
        df_na = df_dict['na'][['na']].dropna().copy()
        df_na['negative_control'] = (df_na['na'] >= 135) & (df_na['na'] <= 145)
        df_na['time_diff'] = df_na.index.get_level_values('time')
        df_na['time_diff'] = df_na['time_diff'].groupby(axis=0, level='stay_id').diff()
        df_na['time_diff'] = df_na['time_diff'].shift(-1)
        df_na['time_negative_control'] = df_na['time_diff'] * df_na['negative_control']
        df_na_percentage = df_na['time_negative_control'].groupby(axis=0, level='stay_id').sum().to_frame()
        df_na_percentage['time_total'] = df_na.reset_index().groupby('stay_id')['time'].max() - \
                                         df_na.reset_index().groupby('stay_id')['time'].min()
        df_na_percentage['percentage'] = df_na_percentage['time_negative_control'] / df_na_percentage['time_total']
        negative_control = (df_na_percentage['percentage'] > 2 / 3).astype(int)
        negative_control.name = 'negative_control'
        negative_control.index.name = 'stay_id'
        try:
            df_final = ((df_final.join(rhythm_control, how='left')).join(rate_control,
                                                                         how='left')).join(hemo_control,
                                                                                           how='left').join(negative_control,
                                                                                                            how='left')
        except:
            df_final = (df_final.join(rhythm_control, how='left')).join(rate_control, how='left')
    else:
        raise ValueError(f'Unknown control_type: {control_type}')
    if control_type == 'survival':
        df_final = ((df_final.join(rhythm_control, how='left')).join(rate_control, how='left')).join(
            hemo_control, how='left')
        df_final = df_final.rename({'time_to_event_hry': 'rhythm_control', 'time_to_event_hr': 'rate_control',
                                    'time_to_event_hemo': 'hemo_control'}, axis=1)
        df_final = df_final.rename({'event_hry': 'rhythm_control_event', 'event_hr': 'rate_control_event',
                                    'event_hemo': 'hemo_control_event'}, axis=1)
        stay_ids = pd.Series(df_final.index.get_level_values('stay_id'), index=df_final.index)
        censor_abs = stay_ids.map(survival_follow_up['survival_censor_abs'])
        for outcome in ['rhythm_control', 'rate_control', 'hemo_control']:
            event_col = outcome + '_event'
            missing_time = df_final[outcome].isna()
            df_final.loc[missing_time, outcome] = censor_abs.loc[missing_time]
            df_final.loc[missing_time, event_col] = 0
            df_final[event_col] = df_final[event_col].fillna(0).astype(int)
            df_final[outcome] = df_final[outcome] - df_final[ref_col]
            df_final[outcome] = _validated_survival_duration(df_final[outcome], outcome)
            at_or_before_window = ~_strictly_after_survival_boundary(
                df_final[outcome], treatment_offset
            )
            event_before_window = ((df_final[event_col] == 1) & at_or_before_window)
            if event_before_window.any():
                invalid_ids = stay_ids.loc[event_before_window].tolist()[:10]
                raise ValueError(f'{outcome} event before treatment window for ICU stays: {invalid_ids}')
    else:
        df_final = df_final.rename({'hry': 'rhythm_control', 'hr': 'rate_control'}, axis=1)
    #df_final = df_final.dropna(subset=['rhythm_control', 'rate_control'])
    # Check if patient died within 24 hours after treatment initiation and if so replace rate and rhythm control with 0
    #df_final.loc[df_final['death'] <= df_final[ref_col] + hr_eval_offset, ['rhythm_control', 'rate_control']] = 0

    # Add length of stay after treatment initiation
    df_final[f'los_after_{ref_col}'] = df_final['los'] - df_final[ref_col]

    # Add difference of heart rates before treatment initiation and 24 hours after treatment initiation as the mean
    # within a two hour interval
    if control_type == 'survival':
        df[ref_col] = df.join(survival_follow_up[[ref_col]], how='left')[ref_col]
    else:
        df[ref_col] = df.join(df_final[[ref_col]]).groupby(axis=0, level='stay_id')[ref_col].ffill()
    df = df.reset_index()
    df['hr'] = df['hr'].apply(_coerce_hr_value)
    df['hr'] = pd.to_numeric(df['hr'], errors='coerce')
    hr_before = df[(df['time'] >= df[ref_col] - 1) &
                   (df['time'] <= df[ref_col])].dropna(subset='hr').groupby('stay_id')['hr'].last()
    hr_after = df[(df['time'] >= df[ref_col] + hr_eval_offset) &
                  (df['time'] <= df[ref_col] +
                   hr_eval_offset+hr_time_span_outcome)].dropna(subset='hr').groupby('stay_id')['hr'].mean()
    hr_diff = hr_before.to_frame().rename({'hr': 'hr_before'},
                                          axis=1).join(hr_after.to_frame().rename({'hr': 'hr_after'}, axis=1))
    hr_diff['hr_diff'] = hr_diff['hr_before'] - hr_diff['hr_after']
    df_final = df_final.join(hr_diff['hr_diff'].dropna().to_frame())

    if verbose:
        new_len = len(df_final)
        print('Patients with measured outcomes:', new_len,
              'Dropped:', old_len - new_len)

    return df_final.droplevel(1)

def find_patients_with_paced_rhythms(df, df_final, final_ids, source):
    df_merged = df.join(df_final[['noaf_time']].droplevel(1)).reset_index().set_index('stay_id')
    if source == 'miiv':
        paced_rhythms = ['A Paced', 'V Paced', 'AV Paced', 'WAP (Wandering atrial pacemaker)']
    elif source == 'aumc':
        paced_rhythms = ['P.M-ritme']
    else:
        raise ValueError('Unknown source:', source)
    df_merged_sub = df_merged[df_merged['time'] < df_merged['noaf_time']].copy()
    df_paced_rhythms = df_merged_sub['hry'].dropna().apply(lambda x: any([True if i in paced_rhythms else
                                                                          False for i in x]))
    df_paced_rhythms = df_paced_rhythms.groupby(axis=0, level='stay_id').any()
    ids_paced_rhythms = list(df_paced_rhythms[df_paced_rhythms].index)
    ids_paced_rhythms = [i for i in ids_paced_rhythms if i in final_ids]

    return ids_paced_rhythms

def get_covariates(df,
                   source,
                   static_covariates,
                   dynamic_covariates,
                   state_covariates,
                   curr_prev_covariates,
                   sum_covariates,
                   concept_dict,
                   time_treat_before_ref_col,
                   ref_col='hemo_time'):
    """
    Loads static and dynamic covariates and adds to final dataframe.
    Args:
        df: Dataframe with selected NOAF patients and their corresponding outcomes.
        source: Source of data.
        static_covariates: List of static covariates.
        dynamic_covariates: List of dynamic covariates.
        state_covariates: List of state covariates such as mechanical ventilation and vasopressor rates.
        curr_prev_covariates: List of covariates that are currently present or in the previous x hours.
        sum_covariates: List of covariates that are summed over the previous 4 hours.
        concept_dict: Dictionary with concepts.
        time_treat_before_ref_col: Time before ref_col event to consider for treatment initiation.
        ref_col: Reference column to which the covariates are related, either 'hemo_time' or 'noaf_time'.
    Returns:
        df: Final dataframe with covariates added.
    """
    # Find outcome and predictor concepts
    concepts = []
    predictors = []
    for concept in np.append(static_covariates, dynamic_covariates):
        if 'concepts' in concept_dict[concept].keys():
            concepts.append(concept)
        else:
            predictors.append(concept)

    # Define stay_ids from df
    stay_ids = list(df.index.get_level_values('stay_id').unique())

    # Load data
    df_covariates = load_concepts.load_concept(source, stay_ids=stay_ids, predictors=predictors, concepts=concepts,
                                               time_lower_bound=12, verbose=False)
    # Load state covariates
    df_state_covariates = load_concepts.load_concept(source, stay_ids=stay_ids, concepts=state_covariates,
                                                     verbose=False)

    # Load current and previous hours covariates
    df_curr_prev_covariates = load_concepts.load_concept(source, stay_ids=stay_ids,
                                                         concepts=list(curr_prev_covariates.keys()),
                                                         verbose=False)

    # Load sum covariates
    df_sum_covariates = load_concepts.load_concept(source, stay_ids=stay_ids, concepts=sum_covariates,
                                                   verbose=False)

    # Get first value of static covariates
    df_static_covariates = df_covariates[static_covariates].dropna(how='all').groupby(axis=0, level='stay_id').first()

    # Get latest measurement of dynamic covariates before treatment initiation
    df_dynamic_covariates = df.join(df_covariates[dynamic_covariates]).reset_index().set_index('stay_id')
    df_dynamic_covariates = df_dynamic_covariates[df_dynamic_covariates['time']
                                                  <= df_dynamic_covariates[ref_col] - time_treat_before_ref_col] \
                                                 .groupby(axis=0, level='stay_id').last()

    # Get current state for state_covariates
    df_state_cov = df.join(df_state_covariates).reset_index().set_index('stay_id')
    duration_columns = [i for i in df_state_covariates.columns if '_duration' in i]
    duration_columns_split = [i.split('_duration')[0] for i in duration_columns]
    non_duration_columns = [i for i in state_covariates if i not in duration_columns_split]
    columns = np.append(non_duration_columns, duration_columns)
    for col in columns:
        df_state_cov[col + '_upper'] = df_state_cov[col] + df_state_cov['time']
    df_state_cov_final = pd.DataFrame(data=None)
    df_state_cov_final.index.name = 'stay_id'
    for col in columns:
        if col in duration_columns:
            df_state_cov_sub = df_state_cov[(df_state_cov['time'] <= df_state_cov[ref_col] - time_treat_before_ref_col)
                                            & (df_state_cov[col + '_upper']
                                               >= df_state_cov[ref_col] - time_treat_before_ref_col)][col.split('_duration')[0]]
            df_state_cov_sub = df_state_cov_sub.groupby(axis=0, level='stay_id').last().to_frame()
            df_state_cov_final = df_state_cov_final.join(df_state_cov_sub, how='outer')
        else:
            df_state_cov_sub = df_state_cov[(df_state_cov['time'] <= df_state_cov[ref_col] - time_treat_before_ref_col) &
                                            (df_state_cov[col + '_upper'] >= df_state_cov[ref_col] - time_treat_before_ref_col)][col]
            df_state_cov_sub = df_state_cov_sub.astype(bool).replace({np.nan: False}).astype(int).to_frame()
            df_state_cov_sub = df_state_cov_sub.groupby(axis=0, level='stay_id').max()
            df_state_cov_final = df_state_cov_final.join(df_state_cov_sub, how='outer')

    # Get current or previous hours covariates
    df_curr_prev_covariates = df_curr_prev_covariates.rename({'hemofilt': 'hemofilt_duration'}, axis=1)
    columns_dur = [i for i in df_curr_prev_covariates.columns if '_duration' in i]
    columns_dur_split = [i.split('_duration')[0] for i in columns_dur]
    columns_stat = [i for i in df_curr_prev_covariates.columns if '_duration' not in i]
    columns_stat = [i for i in columns_stat if i not in columns_dur_split]
    df_curr_prev_cov_dur = df.join(df_curr_prev_covariates[columns_dur]).reset_index().set_index('stay_id')
    df_curr_prev_cov_stat = df.join(df_curr_prev_covariates[columns_stat]).reset_index().set_index('stay_id')
    for col in columns_dur:
        df_curr_prev_cov_dur[col + '_upper'] = df_curr_prev_cov_dur[col] + df_curr_prev_cov_dur['time']
    df_curr_prev_cov_final = pd.DataFrame(data=None)
    df_curr_prev_cov_final.index.name = 'stay_id'
    for col in columns_dur:
        time_limit = curr_prev_covariates[col.split('_duration')[0]]
        sub_df = df_curr_prev_cov_dur[['time', ref_col, col, col + '_upper']].dropna().copy()
        sub_df = ((sub_df['time'] >= (sub_df[ref_col] - time_limit))
                  & (sub_df['time'] < sub_df[ref_col] - time_treat_before_ref_col)
                  | (sub_df[col + '_upper'] >= (sub_df[ref_col] - time_limit))
                  & (sub_df['time'] < sub_df[ref_col] - time_treat_before_ref_col))
        sub_df = sub_df.groupby(axis=0, level='stay_id').max()
        sub_df = sub_df[sub_df].to_frame().rename({0: col.split('_duration')[0]}, axis=1)
        df_curr_prev_cov_final = df_curr_prev_cov_final.join(sub_df, how='outer')
    for col in columns_stat:
        time_limit = curr_prev_covariates[col]
        sub_df = df_curr_prev_cov_stat[['time', ref_col, col]].dropna().copy()
        sub_df = (sub_df['time'] >= (sub_df[ref_col] - time_limit)) & (sub_df['time'] <= sub_df[ref_col] - time_treat_before_ref_col)
        sub_df = sub_df.groupby(axis=0, level='stay_id').max()
        sub_df = sub_df[sub_df].to_frame().rename({0: col}, axis=1)
        df_curr_prev_cov_final = df_curr_prev_cov_final.join(sub_df, how='outer')
    df_curr_prev_cov_final = df_curr_prev_cov_final.replace({True: 1})

    # Get sum of covariates over the previous 4 hours
    df_sum_covariates = df_sum_covariates.join(df[['hemo_time']], how='right')
    df_sum_covariates = df_sum_covariates[
        df_sum_covariates.index.get_level_values('time') <= df_sum_covariates['hemo_time']]
    time_offset = 4
    df_sum_covariates_final = pd.DataFrame(data=None)
    for sum_covariate in sum_covariates:
        df_sum_sub = df_sum_covariates[[sum_covariate, sum_covariate + '_duration', 'hemo_time']].dropna().copy()
        df_sum_sub['time_end'] = df_sum_sub.index.get_level_values('time') + df_sum_sub[sum_covariate + '_duration']
        amounts = []
        for stay_id in df_sum_sub.index.get_level_values('stay_id').unique():
            df_sum_sub_id = df_sum_sub.loc[stay_id].copy()
            amount = 0
            hemo_time = df_sum_sub_id['hemo_time'].values[0]
            for idx in df_sum_sub_id.index:
                time_end = df_sum_sub_id.loc[idx, 'time_end']
                amount_id = df_sum_sub_id.loc[idx, sum_covariate]
                if idx >= hemo_time - time_offset and time_end <= hemo_time:
                    amount += amount_id
                elif idx < hemo_time - time_offset and time_end > hemo_time - time_offset and time_end <= hemo_time:
                    amount += amount_id * (time_end - hemo_time + time_offset) / df_sum_sub_id.loc[
                        idx, sum_covariate + '_duration']
                elif idx < hemo_time - time_offset and time_end > hemo_time:
                    amount += amount_id * time_offset / df_sum_sub_id.loc[idx, sum_covariate + '_duration']
                elif idx >= hemo_time - time_offset and idx < hemo_time and time_end > hemo_time:
                    amount += amount_id * (hemo_time - idx) / df_sum_sub_id.loc[idx, sum_covariate + '_duration']
            amounts.append(amount)
        df_sum_covariates_final = df_sum_covariates_final.join(
            pd.DataFrame(amounts, index=df_sum_sub.index.get_level_values('stay_id').unique()), how='outer').rename(
            {0: sum_covariate}, axis=1)

    # Join data
    df = df.join(df_static_covariates).join(df_dynamic_covariates[dynamic_covariates]).join(df_state_cov_final)\
        .join(df_curr_prev_cov_final).join(df_sum_covariates_final)

    df[state_covariates] = df[state_covariates].fillna(0)
    df[list(curr_prev_covariates.keys())] = df[list(curr_prev_covariates.keys())].fillna(0)
    #columns_stat = [i.split('_oral')[0] for i in columns_stat]
    #columns_dur = [i.split('_duration')[0] for i in columns_dur]
    columns_to_fill = list(set(columns_stat + columns_dur))
    columns_to_fill = [i for i in columns_to_fill if i in df.columns]
    df[columns_to_fill] = df[columns_to_fill].replace({np.nan: 0})

    return df
