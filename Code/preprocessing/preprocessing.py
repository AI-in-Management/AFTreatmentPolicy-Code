import numpy as np
import pandas as pd
import json
from pathlib import Path

from helper import read_data
import load_concepts
from preprocessing_helper import HEMODYNAMIC_MAP_THRESHOLD, get_outcomes, get_covariates


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOC_DIR = PROJECT_ROOT / 'output' / 'preprocessing'
OUTPUT_DIR = PROJECT_ROOT / 'data' / 'final' / 'amio'


def _explode_values(series):
    return series.dropna().apply(
        lambda x: list(x) if isinstance(x, (list, tuple, set, np.ndarray, pd.Series)) else [x]
    ).explode()


def _hemodynamic_worsening_mask(df):
    """Return the paper-defined >20% MAP or inotrope worsening mask."""
    map_worsening = df['map'] < df['map_baseline'] * 0.8
    inotrope_worsening = pd.Series(False, index=df.index)
    for inotrope in ['norepi', 'epi', 'dobu', 'dopa', 'milri']:
        inotrope_worsening |= df[inotrope] > df[f'{inotrope}_baseline'] * 1.2
    return (map_worsening | inotrope_worsening).fillna(False)


def _late_treatment_window_mask(time, time_zero, treatment_offset, outcome_offset):
    """Paper window: strictly after treatment assignment through outcome end."""
    return ((time > time_zero + treatment_offset)
            & (time <= time_zero + outcome_offset))


def _cardioversion_exclusion_window_mask(time, time_zero, pre_offset, outcome_offset):
    """Paper window: from the allowed pre-offset through the inclusive outcome end."""
    return ((time >= time_zero - pre_offset)
            & (time <= time_zero + outcome_offset))


def select_patients(df,
                    source,
                    treatments,
                    dosage,
                    time_wo_af,
                    excl_pacemaker,
                    excl_pats_w_prev_arr,
                    excl_cv,
                    time_treat_before_hemo,
                    treatment_offset,
                    hr_eval_offset,
                    file_ending,
                    verbose=False):
    """
    Selects patients with NOAF without treatment at/before NOAF.
    Args:
        df: Dataframe containing heart rhythm annotations and treatments.
        source: Source of data.
        treatments: List of treatments.
        dosage: Dosage of amiodarone to be considered treated.
        time_wo_af: Time without AF after ICU admissions to be classified as NOAF.
        excl_pacemaker: Boolean indicating whether to exclude patients with pacemaker.
        excl_pats_w_prev_arr: Exclude patients with previous arrhythmias.
        excl_cv: Exclude patients that were treated with electrical cardioversion.
        time_treat_before_hemo: Time of treatment initiation before hemo worsening to consider still as treatment.
        treatment_offset: Time after NOAF in which treatment has to occur to be considered.
        hr_eval_offset: Time offset for heart rate/rhythm evaluation.
        verbose: Print information about patients excluded.

    Returns:
        Dataframe with patients with NOAF without treatment at/before NOAF.
        Times of NOAF onset.

    """
    exclusion_dict = {}

    # Define names for AF depending on dataset and dosages for amiodarone
    if source == 'miiv':
        af_name = 'AF (Atrial Fibrillation)'
    elif source == 'aumc':
        af_name = 'Atr fib'
    else:
        raise ValueError('Unknown source:', source)

    df = df.drop(columns=['hr'], errors='ignore').dropna(how='all').copy()

    # Drop patients without heart rhythm annotations
    ids_w_hry = df['hry'].dropna().index.get_level_values('stay_id').unique()
    old_len = len(df.index.get_level_values('stay_id').unique())
    df = df.loc[ids_w_hry].copy()
    if verbose:
        new_len = len(df.index.get_level_values('stay_id').unique())
        print('Patients with heart rhythm annotations:', new_len,
              'Dropped:', old_len - new_len)
    exclusion_dict['no_hry'] = {'included': new_len, 'excluded': old_len - new_len}

    # Find patients with AF during ICU stay
    af_ids = list(df.dropna(subset='hry')[df['hry'].dropna().apply(lambda x:
                                                                   af_name
                                                                   in x)].index.get_level_values('stay_id').unique())
    old_len = len(df.index.get_level_values('stay_id').unique())
    df = df.loc[af_ids].copy()
    if verbose:
        new_len = len(df.index.get_level_values('stay_id').unique())
        print('Patients with AF:', new_len,
              'Dropped:', old_len - new_len)
    exclusion_dict['af'] = {'included': new_len, 'excluded': old_len - new_len}

    # Find patients with NOAF
    old_len = len(df.index.get_level_values('stay_id').unique())
    if time_wo_af > 0:
        af_first = df['hry'].dropna().groupby(axis=0, level='stay_id').first()
        not_noaf_ids_first = list(af_first[af_first.apply(lambda x: af_name in x)].index)
        df_sub = df.loc[pd.IndexSlice[:, :time_wo_af], 'hry'].dropna().copy()
        not_noaf_ids = list(df_sub[df_sub.apply(lambda x: af_name in x)].index.get_level_values('stay_id'))
        not_noaf_ids = list(set(not_noaf_ids_first + not_noaf_ids))
        df = df.drop(not_noaf_ids)
    else:
        af_first = df['hry'].dropna().groupby(axis=0, level='stay_id').first()
        noaf_ids = list(af_first[af_first.apply(lambda x: af_name not in x)].index)
        df = df.loc[noaf_ids].copy()
    if verbose:
        new_len = len(df.index.get_level_values('stay_id').unique())
        print('Patients with NOAF:', new_len,
              'Dropped:', old_len - new_len)
    exclusion_dict['noaf'] = {'included': new_len, 'excluded': old_len - new_len}

    # Exclude patients with previous arrythmias
    # Arrythmias include VT, SVT, Aflut, complete heart block (AV block 3rd degree)
    if excl_pacemaker:
        arrythmias_before_noaf = ['VT', 'SVT', 'Atr flut', 'Compl. blk', 'AVblock 3',
                                  'VT (Ventricular Tachycardia) ', 'SVT (Supra Ventricular Tachycardia)',
                                  'A Flut (Atrial Flutter) ', '3rd AV (Complete Heart Block) ',
                                  'A Paced', 'V Paced', 'AV Paced', 'WAP (Wandering atrial pacemaker)', 'P.M-ritme',
                                  # 'AVblock 1', 'AVblock 2', 'AVblock 2:1', 'AVblock 3:1', 'AVblock 4:1',
                                  # '1st AV (First degree AV Block) ',
                                  # '2nd AV W-M1 (Second degree AV Block Wenckebach - Mobitz1) ',
                                  # '2nd AV M2 (Second degree AV Block - Mobitz 2) '
                                  ]
    else:
        arrythmias_before_noaf = ['VT', 'SVT', 'Atr flut', 'Compl. blk', 'AVblock 3',
                                  'VT (Ventricular Tachycardia) ', 'SVT (Supra Ventricular Tachycardia)',
                                  'A Flut (Atrial Flutter) ', '3rd AV (Complete Heart Block) ',
                                  # 'AVblock 1', 'AVblock 2', 'AVblock 2:1', 'AVblock 3:1', 'AVblock 4:1',
                                  # '1st AV (First degree AV Block) ',
                                  # '2nd AV W-M1 (Second degree AV Block Wenckebach - Mobitz1) ',
                                  # '2nd AV M2 (Second degree AV Block - Mobitz 2) '
                                  ]
    arrythmias_inb_noaf_treat = ['VT', 'SVT', 'Atr flut', 'Compl. blk', 'AVblock 3',
                                 'VT (Ventricular Tachycardia) ', 'SVT (Supra Ventricular Tachycardia)',
                                 'A Flut (Atrial Flutter) ', '3rd AV (Complete Heart Block) ',
                                 'A Paced', 'V Paced', 'AV Paced', 'WAP (Wandering atrial pacemaker)', 'P.M-ritme',
                                 # 'AVblock 1', 'AVblock 2', 'AVblock 2:1', 'AVblock 3:1', 'AVblock 4:1',
                                 # '1st AV (First degree AV Block) ',
                                 # '2nd AV W-M1 (Second degree AV Block Wenckebach - Mobitz1) ',
                                 # '2nd AV M2 (Second degree AV Block - Mobitz 2) '
                                 ]

    ## Define times of NOAF onset
    ### Shift heart rhythm annotations by one row back
    hry = df['hry'].dropna().copy()
    hry = hry[~hry.index.duplicated()]
    hry = hry.groupby(axis=0, level='stay_id').shift(-1)
    df.loc[hry.index, 'hry_shifted'] = hry
    af_times = df.dropna(subset='hry')[df['hry'].dropna().apply(lambda x: af_name in x)].index
    af_times_shifted = df.dropna(subset='hry_shifted')[df['hry_shifted'].dropna().apply(lambda x: af_name in x)].index
    noaf_time = df.loc[af_times].reset_index().groupby('stay_id')['time'].first()
    noaf_time.name = 'noaf_time'
    noaf_time_shifted = df.loc[af_times_shifted].reset_index().groupby('stay_id')['time'].first()
    noaf_time_shifted.name = 'noaf_time_shifted'
    ## Add dummy variable whether data is before or after NOAF onset
    df.loc[pd.MultiIndex.from_frame(noaf_time.reset_index()), 'after_af'] = 1
    df['after_af'] = df['after_af'].groupby(axis=0, level='stay_id').ffill()
    df['after_af'] = df['after_af'].replace({np.nan: 0})
    ## Join df with noaf_time
    df = df.join(noaf_time.to_frame())
    df = df.join(noaf_time_shifted.to_frame())

    if excl_pats_w_prev_arr:
        hry_before_noaf = _explode_values(df[df['after_af'] == 0]['hry']).copy()
        ids_w_prev_arr = hry_before_noaf[hry_before_noaf.isin(arrythmias_before_noaf)] \
            .index.get_level_values('stay_id').unique()
        old_len = len(df.index.get_level_values('stay_id').unique())
        df = df.drop(ids_w_prev_arr)
        if verbose:
            new_len = len(df.index.get_level_values('stay_id').unique())
            print('Patients without previous arrythmias:', new_len,
                  'Dropped:', old_len - new_len)
        exclusion_dict['prev_arr'] = {'included': new_len, 'excluded': old_len - new_len}

    # Exchange noaft_time with noaf_time_shifted
    df['noaf_time'] = df['noaf_time_shifted']
    df = df.drop(columns=['noaf_time_shifted'])

    # Find hemodynamically unstable patients with respect to NOAF
    old_len = len(df.index.get_level_values('stay_id').unique())
    ## Shift back MAP measurements by one
    map = df['map'].dropna().copy()
    map = map[~map.index.duplicated()]
    map = map.groupby(axis=0, level='stay_id').shift(-1)
    df.loc[map.index, 'map'] = map
    ## Identify whether patient is hemodynamically unstable at NOAF
    df_before_noaf = df[df.index.get_level_values('time') <= df['noaf_time']].copy()

    ### criterion 1: map
    df_before_noaf_criteria1 = df_before_noaf[['map']].groupby(axis=0, level='stay_id').last()
    ids_hemo_before_criteria1 = df_before_noaf_criteria1[
        df_before_noaf_criteria1['map'] < HEMODYNAMIC_MAP_THRESHOLD
    ].index

    ### criteria 2: inotropes
    df_before_noaf1 = df[df.index.get_level_values('time') <= df['noaf_time']].copy()
    df_before_noaf1 = df_before_noaf1.reset_index().set_index('stay_id')
    inotropes = ['norepi', 'epi', 'dopa', 'dobu', 'milri']
    df_before_noaf_criteria2 = pd.DataFrame(data=None, index=df_before_noaf_criteria1.index)
    for inotrope in inotropes:
        df_inotrope = df_before_noaf1[['noaf_time', 'time', inotrope, inotrope + '_duration']].dropna(
            subset=inotrope).groupby(axis=0, level='stay_id').nth(-1)
        df_before_noaf_criteria2[inotrope] = df_inotrope.apply(
            lambda x: x[inotrope] if x['time'] + x[inotrope + '_duration'] >= x['noaf_time'] else np.nan, axis=1)
    ids_hemo_before_criteria2 = list(
        df_before_noaf_criteria2[(df_before_noaf_criteria2['norepi'] >= 0.1) | (df_before_noaf_criteria2['epi'] > 0)
                                 | (df_before_noaf_criteria2['dopa'] > 0) | (df_before_noaf_criteria2['dobu'] > 0)
                                 | (df_before_noaf_criteria2['milri'] > 0)].index)
    ids_hemo_before = np.unique(np.append(ids_hemo_before_criteria1, ids_hemo_before_criteria2))
    all_ids = list(df.index.get_level_values('stay_id').unique())
    ids_non_hemo_before = [i for i in all_ids if i not in ids_hemo_before]

    ## Identify new hemodynamic instability after NOAF for patients who are not at NOAF
    df_non_hemo_before = df.loc[ids_non_hemo_before].copy()
    df_non_hemo_before_after_noaf = df_non_hemo_before[
        df_non_hemo_before.index.get_level_values('time') > df_non_hemo_before['noaf_time']].copy()
    df_non_hemo_before_after_noaf = df_non_hemo_before_after_noaf.reset_index().set_index('stay_id')

    ### criteria 1: map
    df_hemo_after_noaf_criteria1 = df_non_hemo_before_after_noaf[
        df_non_hemo_before_after_noaf['map'] < HEMODYNAMIC_MAP_THRESHOLD
    ]['time'].groupby(axis=0, level='stay_id').min()

    ### criteria 2: inotropes
    df_hemo_after_noaf_criteria2 = df_non_hemo_before_after_noaf[
        (df_non_hemo_before_after_noaf['norepi'] >= 0.1) | (df_non_hemo_before_after_noaf['epi'] > 0)
        | (df_non_hemo_before_after_noaf['dopa'] > 0) | (df_non_hemo_before_after_noaf['dobu'] > 0)
        | (df_non_hemo_before_after_noaf['milri'] > 0)]['time'].groupby(axis=0, level='stay_id').min()
    ids_hemo_after = df_hemo_after_noaf_criteria1.to_frame().join(
        df_hemo_after_noaf_criteria2.to_frame().rename({'time': 'time1'}, axis=1)).min(axis=1)
    ids_hemo_after = ids_hemo_after.to_frame().rename({0: 'hemo_time'}, axis=1)

    ## Identify hemodynamic worsening for patients with hemodynamic instability at NOAF
    df_hemo_before = df.loc[ids_hemo_before].copy()
    ### Get baseline values for comparison
    df_hemo_before_after_noaf = df_hemo_before[
        df_hemo_before.index.get_level_values('time') > df_hemo_before['noaf_time']].copy()
    df_hemo_before_after_noaf = df_hemo_before_after_noaf[
        ['map', 'norepi', 'epi', 'dobu', 'dopa', 'milri']].dropna(how='all')
    df_hemo_before_baseline = df_before_noaf_criteria1.join(df_before_noaf_criteria2).loc[ids_hemo_before]
    df_hemo_before_baseline = df_hemo_before_baseline.rename(
        {i: i + '_baseline' for i in df_hemo_before_baseline.columns}, axis=1)
    df_hemo_before_after_noaf = df_hemo_before_after_noaf.join(df_hemo_before_baseline)
    df_hemo_before_after_noaf = df_hemo_before_after_noaf.reset_index().set_index('stay_id')
    df_hemo_before_after_noaf_worsening = df_hemo_before_after_noaf[
        _hemodynamic_worsening_mask(df_hemo_before_after_noaf)
    ].groupby(axis=0, level='stay_id').nth(0)
    ids_hemo_worsening = df_hemo_before_after_noaf_worsening[['time']].rename({'time': 'hemo_time'},
                                                                                           axis=1)
    df_hemo_final = pd.concat([ids_hemo_after, ids_hemo_worsening])
    if verbose:
        new_len = len(df_hemo_final.index.get_level_values('stay_id').unique())
        print(f'Patients with hemodynamic instability:',
              new_len, 'Dropped:', old_len - new_len)
    exclusion_dict['hemo_instability'] = {'included': new_len, 'excluded': old_len - new_len}

    # Select patients that still have AF when hemodynamic instability starts
    df_hemo_final = df.join(df_hemo_final[['hemo_time']]).dropna(subset='hemo_time')
    df_hemo_final['hemo_time_rel_noaf'] = df_hemo_final['hemo_time'] - df_hemo_final['noaf_time']
    df_hemo_final['time'] = df_hemo_final.index.get_level_values('time')
    df_hry = df_hemo_final[df_hemo_final['time'] <= df_hemo_final['hemo_time']][['hry']].groupby(axis=0,
                                                                                    level='stay_id').last().dropna()
    old_len = len(df_hemo_final.index.get_level_values('stay_id').unique())
    df_hemo_final = df_hemo_final.loc[
        df_hry[df_hry['hry'].apply(lambda x: af_name in x)].index.get_level_values('stay_id').unique()]
    if verbose:
        new_len = len(df_hemo_final.index.get_level_values('stay_id').unique())
        print(f'Patients with AF at hemodynamic instability onset:',
              new_len, 'Dropped:', old_len - new_len)
    exclusion_dict['af_at_hemo_instability'] = {'included': new_len, 'excluded': old_len - new_len}
    df_hemo_final = df_hemo_final.drop(['map', 'norepi', 'epi', 'dobu', 'dopa', 'milri',
                                        'norepi_duration', 'epi_duration', 'dobu_duration', 'dopa_duration',
                                        'milri_duration'], axis=1)

    # Exclude patients that were treated with IV amio within 12 hours until time_treat_before_hemo before hemo onset
    treatment_col = treatments[0]
    assert len(treatments) == 1, 'Only one treatment allowed'
    old_len = len(df_hemo_final.index.get_level_values('stay_id').unique())
    df1 = df_hemo_final[[treatment_col, treatment_col+'_duration', 'hemo_time']].dropna().copy()
    df1['time'] = df1.index.get_level_values(level='time')
    ids_to_drop = df1[(df1['time'] < df1['hemo_time'] - time_treat_before_hemo)
                      & (df1['time'] > df1['hemo_time'] - 12)
                      & (df1[treatment_col] > dosage)
                      & (df1[treatment_col + '_duration'] <= 0.5)
                      ].index.get_level_values('stay_id').unique()
    df_hemo_final = df_hemo_final.drop(ids_to_drop)
    if verbose:
        new_len = len(df_hemo_final.index.get_level_values('stay_id').unique())
        print(f'Patients not treated with IV amio within 12 hours and {time_treat_before_hemo} hour before hemo worsening:',
              new_len, 'Dropped:', old_len - new_len)
    exclusion_dict['treated_before'] = {'included': new_len, 'excluded': old_len - new_len}

    # Define treatment group and exclude patients that were treated but with too small dosage
    ## Split data into treatment and non-treatment data to aggregate amio data by maximum dosage
    ## and add corresponding duration
    data_non_treatment = df_hemo_final[df_hemo_final[treatment_col].isna()].copy()
    data_treatment = df_hemo_final[~df_hemo_final[treatment_col].isna()].copy()
    idx = data_treatment.groupby(axis=0, level=['stay_id', 'time'])[treatment_col].transform(max) == data_treatment[treatment_col]
    data_treatment = data_treatment[idx].copy()
    df = pd.concat([data_non_treatment, data_treatment]).sort_index()
    df1 = df[[treatment_col, treatment_col + '_duration', 'hemo_time']].dropna().copy()
    df1['time'] = df1.index.get_level_values(level='time')
    ids_treated = df1[(df1['time'] >= df1['hemo_time'] - time_treat_before_hemo) &
                      (df1['time'] <= df1['hemo_time'] + treatment_offset)].index.get_level_values('stay_id').unique()
    ids_treated1 = df1[(df1['time'] >= df1['hemo_time'] - time_treat_before_hemo)
                       & (df1['time'] <= df1['hemo_time'] + treatment_offset)
                       & (df1[treatment_col] > dosage)
                       & (df1[treatment_col+'_duration'] <= 0.5)].index.get_level_values('stay_id').unique()
    ids_to_drop1 = [i for i in ids_treated if i not in ids_treated1]
    # old_len = len(df.index.get_level_values('stay_id').unique())
    # df = df.drop(ids_to_drop1)
    df.loc[ids_treated1, 'treated'] = 1
    # if verbose:
    #     new_len = len(df.index.get_level_values('stay_id').unique())
    #     print(f'Patients treated with IV amio but dosage was smaller {dosage}mg:', new_len,
    #           'Dropped:', old_len - new_len)

    ## Exclude patients from control group that were treated with IV amio in between
    ## 12 hours before and onset of hemo instability and after treatment_offset and hr_eval_offset
    # ids_treated_early = df1[(df1['time'] > df1['hemo_time'] - 12)
    #                         & (df1['time'] < df1['hemo_time'])
    #                         & (df1[treatment_col] > dosage)
    #                         & (df1[treatment_col + '_duration'] <= 0.5)].index.get_level_values('stay_id').unique()
    ids_treated_late = df1[_late_treatment_window_mask(
                           df1['time'], df1['hemo_time'], treatment_offset, hr_eval_offset)
                           & (df1[treatment_col] > dosage)
                           & (df1[treatment_col+'_duration'] <= 0.5)].index.get_level_values('stay_id').unique()
    #ids_to_drop2 = [i for i in ids_treated_early if i not in ids_treated1]
    ids_to_drop3 = [i for i in ids_treated_late if i not in ids_treated1]
    old_len = len(df.index.get_level_values('stay_id').unique())
    #df = df.drop(np.unique(np.append(ids_to_drop2, ids_to_drop3)))
    df = df.drop(ids_to_drop3)
    if verbose:
        new_len = len(df.index.get_level_values('stay_id').unique())
        print('Patients treated with IV amio but in 12 hours before hemo instability onset or'
              ' in between treatment determination and outcome assessment:', new_len,
              'Dropped:', old_len - new_len)
    exclusion_dict['amio_before_inbetween'] = {'included': new_len, 'excluded': old_len - new_len}

    ## Exclude patients that were treated with electrical cardioversion in between hemo_time and hr_eval_offset
    if excl_cv:
        old_len = len(df.index.get_level_values('stay_id').unique())
        df1 = df[['cv', 'hemo_time']].dropna(subset='cv').copy()
        df1['time'] = df1.index.get_level_values('time')
        ids_treated_cv = df1[_cardioversion_exclusion_window_mask(
            df1['time'], df1['hemo_time'], time_treat_before_hemo, hr_eval_offset
        )].index.get_level_values('stay_id').unique()
        df = df.drop(ids_treated_cv)
        if verbose:
            new_len = len(df.index.get_level_values('stay_id').unique())
            print('Patients treated with electrical cardioversion in between treatment determination '
                  'and outcome assessment:',
                  new_len, 'Dropped:', old_len - new_len)
        exclusion_dict['cv_inbetween'] = {'included': new_len, 'excluded': old_len - new_len}

    # # Check whether patients still have AF when treated with IV amiodarone
    # df1 = df[df['treated'] == 1][[treatment_col, 'hemo_time']].dropna().copy()
    # df1['time'] = df1.index.get_level_values(level='time')
    # df['treat_time'] = pd.Series(df.index.get_level_values(0)).map(
    #     df1.groupby(axis=0, level='stay_id')['time'].min()).values
    # df1 = df[['hry', 'treat_time', 'hemo_time']].dropna().copy()
    # df1['time'] = df1.index.get_level_values(level='time')
    # ids_to_drop = df1[df1['time'] > df1['hemo_time']].groupby(axis=0, level='stay_id').first()['hry'] \
    #     .apply(lambda x: np.nan if af_name in x else 1).dropna().index
    # old_len = len(df.index.get_level_values('stay_id').unique())
    # df = df.drop(ids_to_drop)
    # if verbose:
    #     new_len = len(df.index.get_level_values('stay_id').unique())
    #     print('Patients with AF at treatment initiation:', new_len,
    #           'Dropped:', old_len - new_len)

    df = df[['hemo_time_rel_noaf', 'hemo_time', 'noaf_time', 'los', 'treated']].groupby(axis=0, level='stay_id').first()
    df['treated'] = df['treated'].fillna(0)

    # Add baseline values for outcome evaluation
    baseline_values = df_hemo_before_after_noaf[['norepi_baseline', 'epi_baseline', 'dopa_baseline', 'dobu_baseline',
                                                 'milri_baseline', 'map_baseline']].groupby(axis=0, level='stay_id').first()
    df = df.join(baseline_values)

    # Store exclusion counts relative to the repository, independent of the caller's cwd.
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    with open(DOC_DIR / f'exclusion_dict_{source}_{file_ending}.json', 'w') as f:
        json.dump(exclusion_dict, f)

    return df


def add_patient_id(df, source, adm_info):
    """Attach one patient identifier to each ICU stay without changing the stay index."""
    if source == 'miiv':
        id_mapping = adm_info.reset_index()[['stay_id', 'subject_id']].rename(
            columns={'subject_id': 'patient_id'}
        )
    elif source == 'aumc':
        admissions_path = PROJECT_ROOT / 'data' / 'aumc' / 'reduced' / 'admissions.parquet'
        if not admissions_path.exists():
            raise FileNotFoundError(f'Patient ID mapping not found: {admissions_path}')
        id_mapping = pd.read_parquet(admissions_path, columns=['admissionid', 'patientid']).rename(
            columns={'admissionid': 'stay_id', 'patientid': 'patient_id'}
        )
    else:
        raise ValueError(f'Unknown source: {source}')

    conflicting_ids = id_mapping.groupby('stay_id')['patient_id'].nunique(dropna=True)
    if (conflicting_ids > 1).any():
        raise ValueError(f'Multiple patient IDs found for {source} ICU stays')
    id_mapping = id_mapping.drop_duplicates('stay_id').set_index('stay_id')

    df = df.join(id_mapping[['patient_id']], how='left')
    if df['patient_id'].isna().any():
        missing = df.index[df['patient_id'].isna()].tolist()[:10]
        raise ValueError(f'Missing patient IDs for {source} ICU stays (examples: {missing})')

    return df[['patient_id'] + [column for column in df.columns if column != 'patient_id']]

def load_eligible_population(source, treatments, dosage, aumc_care_type, time_upper_bound,
                             time_wo_af, excl_pacemaker, excl_pats_w_prev_arr, excl_cv,
                             time_treat_before_hemo, treatment_offset, hr_eval_offset, file_ending, verbose):
    # Load heart rhythm/rate and death data
    df_all = load_concepts.load_concept(source, concepts=np.append(treatments, ['hry', 'hr', 'death', 'map',
                                                                                'norepi', 'epi', 'dobu', 'dopa',
                                                                                'milri', 'cv', 'na']),
                                        aumc_care_type=aumc_care_type, time_upper_bound=time_upper_bound)

    # Load adm_info data
    adm_info = read_data(f'adm_info_{source}').set_index('stay_id')

    # Merge data with los data
    df_merged = df_all.join(adm_info[['los']], how='left')

    # Restrict data to ICU data
    mask = list(df_merged.reset_index()['time'] <= df_merged.reset_index()['los'])
    df_icu = df_merged[mask].copy()

    # Select patients
    df_selected = select_patients(df=df_icu,
                                  source=source,
                                  treatments=treatments,
                                  dosage=dosage,
                                  time_wo_af=time_wo_af,
                                  excl_pacemaker=excl_pacemaker,
                                  excl_pats_w_prev_arr=excl_pats_w_prev_arr,
                                  excl_cv=excl_cv,
                                  time_treat_before_hemo=time_treat_before_hemo,
                                  treatment_offset=treatment_offset,
                                  hr_eval_offset=hr_eval_offset,
                                  file_ending=file_ending,
                                  verbose=verbose)

    return df_merged.loc[df_selected.index].copy(), df_selected, adm_info


def get_data(source,
             treatments,
             dosage,
             static_covariates,
             dynamic_covariates,
             state_covariates,
             curr_prev_covariates,
             sum_covariates,
             concept_dict,
             aumc_care_type,
             time_upper_bound,
             time_wo_af,
             excl_pacemaker,
             excl_pats_w_prev_arr,
             excl_cv,
             time_treat_before_hemo,
             treatment_offset,
             time_tolerance_death,
             control_type,
             time_tolerance,
             hr_eval_offset,
             hr_time_span_outcome,
             hr_threshold,
             hr_std_threshold,
             hr_los_time_span,
             store,
             verbose,
             file_ending,
             minimum_baseline_hr=110,
             prepared_population=None
             ):
    if prepared_population is None:
        prepared_population = load_eligible_population(
            source, treatments, dosage, aumc_care_type, time_upper_bound, time_wo_af,
            excl_pacemaker, excl_pats_w_prev_arr, excl_cv, time_treat_before_hemo,
            treatment_offset, hr_eval_offset, file_ending, verbose)
    df_merged, df_selected, adm_info = prepared_population

    # Get outcomes
    df_outcomes = get_outcomes(df=df_merged,
                               df_final=df_selected,
                               source=source,
                               time_tolerance_death=time_tolerance_death,
                               control_type=control_type,
                               treatment_offset=treatment_offset,
                               time_tolerance=time_tolerance,
                               excl_pacemaker=excl_pacemaker,
                               hr_eval_offset=hr_eval_offset,
                               hr_time_span_outcome=hr_time_span_outcome,
                               hr_threshold=hr_threshold,
                               hr_std_threshold=hr_std_threshold,
                               hr_los_time_span=hr_los_time_span,
                               verbose=verbose,
                               ref_col='hemo_time')

    # Get covariates
    df_final = get_covariates(df=df_outcomes,
                              source=source,
                              static_covariates=static_covariates,
                              dynamic_covariates=dynamic_covariates,
                              state_covariates=state_covariates,
                              curr_prev_covariates=curr_prev_covariates,
                              sum_covariates=sum_covariates,
                              concept_dict=concept_dict,
                              time_treat_before_ref_col=time_treat_before_hemo,
                              ref_col='hemo_time')

    # Fill missing values for fio2, where mechanical ventilation is not present, with 21
    df_final.loc[df_final['mech_vent'] == 0, 'fio2'] = 21

    # Fill missing values for hemofilt with 0
    df_final['hemofilt'] = df_final['hemofilt'].fillna(0)

    if minimum_baseline_hr is not None:
        old_len = len(df_final)
        df_final = df_final.loc[df_final['hr'] > minimum_baseline_hr]
        if verbose:
            print(f'Patients with heart rate > {minimum_baseline_hr} bpm:', len(df_final),
                  'Dropped:', old_len - len(df_final))

    # Survival folds must be grouped by patient rather than by ICU stay.
    if control_type == 'survival':
        df_final = add_patient_id(df_final, source, adm_info)

    # Store data
    if store:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        parquet_path = OUTPUT_DIR / f'df_{source}_{file_ending}.parquet'
        csv_path = OUTPUT_DIR / f'df_{source}_{file_ending}.csv'
        parquet_tmp = OUTPUT_DIR / f'.{parquet_path.name}.publishing'
        csv_tmp = OUTPUT_DIR / f'.{csv_path.name}.publishing'
        try:
            df_final.to_parquet(parquet_tmp)
            df_final.to_csv(csv_tmp)
            parquet_tmp.replace(parquet_path)
            csv_tmp.replace(csv_path)
        finally:
            parquet_tmp.unlink(missing_ok=True)
            csv_tmp.unlink(missing_ok=True)

    return df_final
