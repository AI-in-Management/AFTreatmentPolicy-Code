import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


def calculate_concept(df, concept):
    """
    This function calculates a concept which consists of subconcepts.
    """
    df = df.copy()
    if concept == 'bmi':
        concept_column = df['weight'] / ((df['height'] / 100) ** 2)
    elif concept == 'pafi':
        concept_column = pafi(df)
    elif concept == 'vaso_inotrop_ind':
        concept_column = df[['dopa_ind', 'norepi_ind', 'dobu_ind',
                             'epi_ind', 'vaso_ind', 'milri_ind']].any(axis=1)
    elif concept in ['sofa_cardio', 'sofa_cns', 'sofa_coag', 'sofa_liver', 'sofa_renal', 'sofa_resp']:
        concept_column = sofa_part(df, concept)
    elif concept == 'sofa':
        concept_column = df[['sofa_cardio', 'sofa_cns', 'sofa_coag',
                             'sofa_liver', 'sofa_renal', 'sofa_resp']].sum(axis=1)
    elif concept == 'urine24':
        concept_column = compute_urine24(df)
    elif concept == 'susp_inf':
        concept_column = susp_inf(df)
    elif concept == 'sep3':
        concept_column = sep3(df)
    elif concept == 'aki':
        concept_column = aki(df)
    elif concept == 'rfrv':
        df['cpap_state'] = duration_to_state(df[['cpap']])
        df['mech_vent_state'] = duration_to_state(df[['mech_vent']])
        df['rfrv'] = (df['pafi'] <= 300) & ((df['mech_vent_state'] == True) |
                                                (df['cpap_state'] == True)) & (df['peep_set'] >= 5)
        df.loc[(((df['mech_vent_state'] == True) | (df['cpap_state'] == True)) & df['pafi'].isna()), 'rfrv'] = np.nan
        concept_column = df['rfrv']
    elif concept == 'gcs':
        df['gcs'] = df['egcs'] + df['mgcs'] + df['vgcs']
        df.loc[(~df[['egcs', 'mgcs', 'vgcs']].isna()).sum(axis=1) != 3, 'gcs'] = np.nan
        df.loc[(df['ett_gcs'] == 0) | (df['rass'] <= -2), 'gcs'] = np.nan
        concept_column = df['gcs']
    else:
        raise NotImplementedError(f'Concept {concept} is not implemented yet.')

    return concept_column

def duration_to_state(df):
    """
    Annotates timestamp with True if patient gets mechanically ventilated or CPAP is applied.
    """
    df = df.copy()
    col = df.columns
    assert len(col) == 1, 'More than one column present in dataframe.'
    col = col[0]
    df[col+'_state'] = df[col] + df.index.get_level_values('time')
    df[col+'_state'] = df[col+'_state'].groupby(axis=0, level='stay_id').ffill()
    df[col+'_state'] = df[col+'_state'] - df.index.get_level_values('time')
    df[col+'_state'] = df[col+'_state'] >= 0

    return df[col+'_state']


def compute_urine24(df):
    """
    Computes urine output within 24 hours. Only defined 24h after ICU admission.
    """
    df = df.copy()
    df = df.reset_index()
    df['timedelta'] = pd.to_timedelta(df['time'], unit='h')
    df = df[['stay_id', 'time', 'timedelta', 'urine']]
    df['urine24'] = list(df.groupby('stay_id').rolling('24h', on='timedelta').urine.sum())
    df.loc[df['timedelta'] < pd.to_timedelta(24, unit='h'), 'urine24'] = np.nan
    df = df.set_index(['stay_id', 'time'])

    return df['urine24']


def sofa_part(df, concept):
    """
    Calculate part of the SOFA score.
    """
    df = df.copy()
    df[concept] = np.nan
    if concept == 'sofa_cardio':
        for drug in ['dobu', 'dopa', 'epi', 'norepi']:
            df[drug + '_duration'] = duration_to_state(df[[drug + '_duration']])
            df.loc[df[drug + '_duration'], drug] = df.groupby(axis=0, level='stay_id')[drug].ffill()
        df.loc[df['map'] >= 70, concept] = 0
        df.loc[df['map'] < 70, concept] = 1
        df.loc[(df['dopa'] <= 5) | (~df['dobu'].isna()), concept] = 2
        df.loc[(df['dopa'] > 5) | (df['epi'] <= 0.1) | (df['norepi'] <= 0.1), concept] = 3
        df.loc[(df['dopa'] > 15) | (df['epi'] > 0.1) | (df['norepi'] > 0.1), concept] = 4
    elif concept == 'sofa_cns':
        df['gcs'] = df[['vgcs_int', 'egcs', 'mgcs']].sum(axis=1)
        df.loc[(df['vgcs_int'] == 0) | (df['rass'] <= -2), 'gcs'] = np.nan
        df.loc[df[['vgcs_int', 'egcs', 'mgcs']].isna().any(axis=1), 'gcs'] = np.nan
        df.loc[df['gcs'] == 15, concept] = 0
        df.loc[(df['gcs'] >= 13) | (df['gcs'] <= 14), concept] = 1
        df.loc[(df['gcs'] >= 10) & (df['gcs'] <= 12), concept] = 2
        df.loc[(df['gcs'] >= 6) & (df['gcs'] <= 9), concept] = 3
        df.loc[df['gcs'] < 6, concept] = 4
    elif concept == 'sofa_coag':
        df.loc[df['plt'] >= 150, concept] = 0
        df.loc[df['plt'] < 150, concept] = 1
        df.loc[df['plt'] < 100, concept] = 2
        df.loc[df['plt'] < 50, concept] = 3
        df.loc[df['plt'] < 20, concept] = 4
    elif concept == 'sofa_liver':
        df.loc[df['bili'] < 1.2, concept] = 0
        df.loc[df['bili'] >= 1.2, concept] = 1
        df.loc[df['bili'] >= 2.0, concept] = 2
        df.loc[df['bili'] >= 6.0, concept] = 3
        df.loc[df['bili'] > 12, concept] = 4
    elif concept == 'sofa_renal':
        df.loc[df['crea'] < 1.2, concept] = 0
        df.loc[df['crea'] < 2, concept] = 1
        df.loc[df['crea'] < 3.5, concept] = 2
        df.loc[((df['crea'] < 5) & (df['crea'] >= 3.5)) |
               ((df['urine24'] < 500) & (df['urine24'] >= 200)), concept] = 3
        df.loc[(df['crea'] > 5) | (df['urine24'] < 200), concept] = 4
    elif concept == 'sofa_resp':
        df['cpap_state'] = duration_to_state(df[['cpap']])
        df['mech_vent_state'] = duration_to_state(df[['mech_vent']])
        df.loc[df['pafi'] >= 400, concept] = 0
        df.loc[df['pafi'] < 400, concept] = 1
        df.loc[df['pafi'] < 300, concept] = 2
        df.loc[(df['pafi'] < 200) & ((df['mech_vent_state'] == True) | (df['cpap_state'] == True)), concept] = 3
        df.loc[(df['pafi'] < 100) & ((df['mech_vent_state'] == True) | (df['cpap_state'] == True)), concept] = 4

    return df[concept]


def susp_inf(df):
    """
    Label time steps with True where infection is susptected.
    Defined by either a prescription of abx with a culture sampling in the next 24 hours
    or a culture sampling with prescription of abx in the next 72 hours.
    """
    df = df.mul(df.index.get_level_values('time'), axis=0)
    df = df.groupby(axis=0, level='stay_id').bfill()
    df['time_diff'] = df['samp'] - df['abx']
    df['susp_inf'] = ((df['time_diff'] < 24) & (df['time_diff'] >= 0)
                      | (df['time_diff'] > - 72) & (df['time_diff'] <= 0))

    return df['susp_inf'].astype(int)


def unique_non_null(s):
    return s.dropna().unique()


def diff_to_bool(times_diff):
    return np.array([True if (i >= -48 and i <= 0) or (i <= 24 and i >= 0) else False for i in times_diff])


def sofa1(df):
    return np.array([df[0] if i else np.nan for i in df[1]])


def sofa_window_start(df):
    first = np.repeat(np.nan, len(df['in_window'].iloc[0]))
    for i, row in df.iterrows():
        for idx, j in enumerate(row['in_window']):
            if j and np.isnan(first[idx]):
                first[idx] = row.sofa
    return first


def nan_outside_window(df):
    return np.array([df[0][i] if df[1][i] else np.nan for i in range(len(df[0]))])


def label_sep3(sofa_diff):
    ret = np.array([True if i >= 2 else False for i in sofa_diff]).any()
    return ret


def sep3(df):
    """
    Labels patients with a change in SOFA score >=2 and a suspected infection as septic.
    """
    df['susp_inf'] = df['susp_inf'].replace(0, np.nan)
    df['susp_inf_time'] = df['susp_inf'].mul(df.index.get_level_values('time'))
    unique = df.groupby(axis=0, level='stay_id').susp_inf_time.apply(unique_non_null)
    unique = unique.rename('susp_inf_times')
    df = df.join(unique)
    df['susp_inf_times_diff'] = df['susp_inf_times'] - df.index.get_level_values('time')
    df['in_window'] = df.susp_inf_times_diff.transform(diff_to_bool)
    df['sofa1'] = df[['sofa', 'in_window']].apply(sofa1, axis=1)
    df_sofa_window_start = df[['sofa', 'in_window']].groupby(axis=0,
                                                             level='stay_id').apply(sofa_window_start)
    df_sofa_window_start = df_sofa_window_start.rename('sofa_window_start')
    df = df.join(df_sofa_window_start)
    df['sofa_window_start'] = df[['sofa_window_start', 'in_window']].apply(nan_outside_window, axis=1)
    df['sofa_diff'] = df['sofa'] - df['sofa_window_start']
    df['sep3'] = df.sofa_diff.transform(label_sep3)

    return df['sep3']


def aki(df):
    """
    Labels patients with AKI if serum creatinine is increased by >=0.3mg/dl within 48 hours or
    by 1.5 x baseline value (occurred within the 7 days prior to the ICU admission) or if urine volume
    <0.5 ml/kg/h for 6 hours.
    """

    # Calculate baseline serum creatinine levels as the mean value of all measurements in the 7 days prior to admission
    crea_baseline = df.loc[pd.IndexSlice[:, -7*24:-1], 'crea'].groupby(axis=0, level='stay_id').median()
    df = df.join(crea_baseline.rename('crea_baseline'))

    # Exclude admissions with baseline serum creatinine levels > scr_exclusion_value mg/dl
    scr_exclusion_value = 4
    ids_to_drop = list(df[df['crea_baseline'] > scr_exclusion_value].index.get_level_values('stay_id').unique())
    print(f'{len(ids_to_drop)} admissions were dropped for predicting AKI due to baseline serum creatinine levels'
          f'> {scr_exclusion_value} mg/dl')

    df['timedelta'] = pd.to_timedelta(df.index.get_level_values('time'), unit='h')

    # Calculate minimum of serum creatinine measurements within a backward 48h window for each admission
    df['crea_min_48h'] = df[['crea', 'timedelta']].groupby(axis=0, level='stay_id') \
        .rolling('48h', min_periods=1, on='timedelta').min().crea.to_list()

    # Calculate difference between serum creatinine measurement and minimum within 48h window
    df.loc[:, 'crea_diff'] = df['crea'] - df['crea_min_48h']

    # Label patients with a serum creatinine increase of >= 0.3 with AKI
    df['aki_crea_diff'] = df['crea_diff'] >= 0.3

    # Label patients with a serum creatinine >= 1.5 x baseline value with AKI
    df['aki_crea_baseline'] = df['crea'] >= 1.5 * df['crea_baseline']

    # Calculate urine output per weight
    df['urine/weight'] = df['urine'] / df['weight']

    # Label patient with AKI if urine output is less than 0.5 ml/kg for 6 hours
    df_urine = df[df['urine/weight'] < 0.5].copy()
    df_urine = df_urine.reset_index()
    df_urine.loc[:, 'time_6_shift'] = list(df_urine.groupby('stay_id').time.shift(5))
    df_urine.loc[:, 'time_diff'] = df_urine['time'] - df_urine['time_6_shift']
    df_urine = df_urine[df_urine['time_diff'] == 5]
    df_urine = df_urine.set_index(['stay_id', 'time'])
    df.loc[df_urine.index, 'aki_urine'] = True
    df['aki_urine'] = df['aki_urine'].replace(np.nan, False)

    # Label patient with AKI if any of the three conditions is fulfilled
    df['aki'] = df[['aki_crea_diff', 'aki_crea_baseline', 'aki_urine']].any(axis=1)

    # Give patient nan value for AKI if neither urine output per weight or serum creatinine has been recorded
    df.loc[(df['crea'].isna() & df['urine/weight'].isna()), 'aki'] = np.nan

    # Annotate admissions with baseline serum creatinine levels > scr_exclusion_value mg/dl with nan
    df.loc[ids_to_drop, 'aki'] = np.nan

    return df['aki']

def pafi(df):
    """
    Calculates Horowitz index (PaO2/FiO2).
    Missing values of FIO2 get forward filled as long as the patient gets ventilated,
    otherwise FIO2 is set to 21.
    Missing values of PaO2 get forward filled indefinitely.
    """
    df = df.copy()
    df['mech_vent1'] = duration_to_state(df[['mech_vent']])
    df.loc[df['mech_vent1'], 'fio2'] = df[df['mech_vent1']].groupby(axis=0, level='stay_id')['fio2'].ffill()
    df.loc[df['fio2'].isna(), 'fio2'] = 21
    df['po2'] = df['po2'].groupby(axis=0, level='stay_id').ffill()

    return df['po2'] / df['fio2'] * 100
