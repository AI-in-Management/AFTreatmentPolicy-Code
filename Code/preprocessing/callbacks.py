import numpy as np
import pandas as pd

from helper import calculate_duration


def convert_unit(df, itemid, type_, value):
    """
    Converts unit for items with specific itemid or for all values in column "itemid".
    """
    if type_ == 'mul':
        if type(itemid) == list:
            try:
                df['value'] *= np.where(df['itemid'].isin(itemid), value, 1)
            except:
                df['valuenum'] *= np.where(df['itemid'].isin(itemid), value, 1)
        else:
            df[itemid] = df[itemid] * value
    elif type_ == 'fahr_to_cels':
        df['valuenum'] -= np.where(df['itemid'].isin(itemid), value[0], 0)
        df['valuenum'] /= np.where(df['itemid'].isin(itemid), value[1], 1)
    else:
        raise NotImplementedError(f'{type_} is not implemented yet.')

    return df

def convert_duration(df):
    """
    Converts duration from mins to hours.
    """
    if 'duration' not in df.columns:
        df['valuenum'] = df['value'] / 60
    else:
        df['duration'] = df['duration'] / 60

    return df

def compute_duration(df):
    """
    Computes duration of infusions. Merges all infusions that are continuous even though rate changes.
    Returns the starttime and duration for each such continuous infusion.
    """
    starttimes = list(pd.to_datetime(df['starttime']).sort_values().iloc[1:])
    endtimes = list(pd.to_datetime(df['endtime']).sort_values().iloc[:-1])

    unique_starts = pd.concat([pd.Series(pd.to_datetime(df['starttime']).sort_values().iloc[0]),
                               pd.Series([i for i in starttimes if i not in endtimes], dtype='O')])
    unique_starts = unique_starts.sort_values().reset_index(drop=True)
    unique_ends = pd.concat([pd.Series(pd.to_datetime(df['endtime']).sort_values().iloc[-1]),
                               pd.Series([i for i in endtimes if i not in starttimes], dtype='O')])
    unique_ends = unique_ends.sort_values().reset_index(drop=True)

    duration = (unique_ends - unique_starts).dt.total_seconds() / 3600
    unique_starts = unique_starts.to_frame().rename({0: 'starttime'}, axis=1)
    duration = duration.to_frame().rename({0: 'duration'}, axis=1)

    return unique_starts.join(duration)

def apply_map(df, map_, val_var):
    """
    Applies mapping of values.
    """
    if type(map_) == list:
        map_ = {i:1 for i in map_}
    df.loc[:, val_var] = df.loc[:, val_var].replace(map_)

    return df

def relative_value(df, df_comparison, type_, type_of_concept):
    """
    Computes the relative value of a measurement in comparison to another measurement,
    e.g. basophils in comparison to the total number of white blood cells.
    """
    if type_of_concept == 'predictors':
        time_col = 'registeredat'
    else:
        time_col = 'measuredat'
    df = df.set_index(['admissionid', time_col])
    df_comparison = df_comparison.set_index(['admissionid', time_col])
    df_merged = df.join(df_comparison, rsuffix='_comparison')
    if type_ == 'in_%':
        df_merged['value'] = df_merged['value'] / df_merged['value_comparison'] * 100
    else:
        raise NotImplementedError('Other relative values than in percent are not implemented yet.')
    df_merged = df_merged.reset_index()[['admissionid', time_col, 'value']]

    return df_merged

def drug_rate_per_kg_aumc(df, df_admissions, weight_map):
    """
    Calculates the drug rate per kg for aumc data.
    """
    df_admissions = apply_map(df_admissions, weight_map, 'weightgroup')
    df_admissions = df_admissions.set_index('admissionid')
    df = df[df['administered'] > 0].copy()
    df['rate'] = df['administered'] * 1000 / df['duration']
    df = df.set_index('admissionid')
    df = df.join(df_admissions['weightgroup'].to_frame())
    df['rate'] = df['rate'] / df['weightgroup']
    df = df.reset_index().rename({'duration': 'duration1'}, axis=1)

    return df

def cpap_miiv(df):
    """
    Calculates duration of continuous positive airway pressure for miiv data.
    """
    def find_state_changes(df):
        return df[df['value'].ne(df['value'].shift())]

    def rename_states(df):
        values = []
        for i, value in enumerate(df['value']):
            if value == 'Off' and i > 0:
                i -= 1
            if i > 0:
                i -= int(1 * i * 0.5)
            values.append(value + str(i))

        return values

    def compute_cpap_duration(df):
        range_ = int(df['value'].max()[-1])
        charttimes_list = []
        durations_list = []
        for i in range(range_ + 1):
            try:
                ontime = df.loc[df['value'] == 'On' + str(i), 'charttime'].iloc[0]
            except:
                ontime = df.loc[df['value'] == 'Off' + str(i), 'intime'].iloc[0]
            charttimes_list.append(ontime)
            try:
                offtime = df.loc[df['value'] == 'Off' + str(i), 'charttime'].iloc[0]
                durations_list.append((pd.to_datetime(offtime) - pd.to_datetime(ontime)).total_seconds() / 3600)
            except:
                offtime = df.loc[df['value'] == 'On' + str(i), 'outtime'].iloc[0]
                durations_list.append((pd.to_datetime(offtime) - pd.to_datetime(ontime)).total_seconds() / 3600)

        return charttimes_list, durations_list

    df = df.sort_values(['stay_id', 'charttime'])
    df = df.groupby('stay_id', group_keys=False).apply(find_state_changes).reset_index(drop=True)
    df['value'] = list(df.groupby('stay_id').apply(rename_states).explode())
    df = df.groupby('stay_id').apply(compute_cpap_duration)
    charttime = df.apply(lambda x: x[0]).explode()
    duration = df.apply(lambda x: x[1]).explode()
    df = pd.DataFrame(data=None, index=charttime.index)
    df['charttime'] = charttime
    df['duration'] = duration
    df['itemid'] = 227583
    df['value'] = 1

    return df

def iv_rate(df, source, concept):
    """
    Calculates rates for infusions and boluses.
    """
    if 'duration' not in df.columns:
        df['duration'] = calculate_duration(df)
    df = df.rename({'administeredunit': 'amountuom',
                    'administered': 'amount'}, axis=1)
    if source == 'aumc':
        df = df[df['ordercategoryid'].isin([17, 24, 55, 65, 61])].copy()
    if concept == 'digox' and source == 'miiv':
        mask = (df['amountuom'] == 'mcg') & (df['amount'] > 1)
        df.loc[mask, 'amount'] = df.loc[mask, 'amount'] / 1000
        mask = (df['amountuom'] == 'mg') & (df['amount'] > 5)
        df.loc[mask, 'amount'] = df.loc[mask, 'amount'] / 1000
    else:
        df.loc[df['amountuom'] == 'mcg', 'amount'] = df.loc[df['amountuom'] == 'mcg', 'amount'] / 1000
        df.loc[df['amountuom'] == 'µg', 'amount'] = df.loc[df['amountuom'] == 'µg', 'amount'] / 1000
        df.loc[df['amountuom'] == 'g', 'amount'] = df.loc[df['amountuom'] == 'g', 'amount'] * 1000
        df.loc[df['amountuom'] == 'grams', 'amount'] = df.loc[df['amountuom'] == 'grams', 'amount'] * 1000
    ids_with_unit_dose = df[df['amountuom'] == 'dose'].index
    df = df.drop(ids_with_unit_dose)
    if concept == 'amio_iv':
        df['valuenum'] = df['amount']
    else:
        df['valuenum'] = df['amount'] / df['duration']
    df['duration'] = df['duration'] / 60
    df = df.rename({'duration': 'duration1'}, axis=1)
    try:
        df = df.drop('rate', axis=1)
    except:
        pass

    return df

def prescriptions(df, stop_var):
    """
    Adds durations for prescriptions.
    """
    if 'duration' not in df.columns:
        df['duration'] = calculate_duration(df, endcol=stop_var)
    df = df.rename({'dose_val_rx': 'dose'}, axis=1)
    df['valuenum'] = df['dose']
    df['duration'] = df['duration'] / 60
    try:
        df = df.drop('rate', axis=1)
    except:
        pass

    return df.rename({'duration': 'duration1'}, axis=1)

def oral_rate(df, source, concept):
    """
    Calculates dosages for oral medication.
    """
    if source == 'aumc':
        df = df.rename({'administeredunit': 'amountuom',
                        'administered': 'amount'}, axis=1)
        df = df[~df['ordercategoryid'].isin([17, 55, 65, 61])].copy()
        df.loc[df['amountuom'] == 'mcg', 'amount'] = df.loc[df['amountuom'] == 'mcg', 'amount'] / 1000
        df.loc[df['amountuom'] == 'µg', 'amount'] = df.loc[df['amountuom'] == 'µg', 'amount'] / 1000
        df.loc[df['amountuom'] == 'g', 'amount'] = df.loc[df['amountuom'] == 'g', 'amount'] * 1000
        df.loc[df['amountuom'] == 'grams', 'amount'] = df.loc[df['amountuom'] == 'grams', 'amount'] * 1000
    elif source == 'miiv':
        if concept == 'amio_oral':
            treatments = ['amiodarone']
        elif concept == 'bb_oral':
            treatments = ['metoprolol', 'atenolol', 'esmolol', 'labetalol', 'propranolol']
        elif concept == 'ccb_oral':
            treatments = ['diltiazem', 'verapamil']
        elif concept == 'digox_oral':
            treatments = ['digoxin']
        elif concept == 'mgso_oral':
            treatments = ['magnesium sulfate']
        else:
            raise ValueError('Unknown treatment:', concept)
        emar_medications = list(df['medication'].dropna().unique())
        meds = [med for med in emar_medications for treat in treatments if
                treat in med.lower() and 'replace' not in med.lower()
                and 'control' not in med.lower() and 'placebo' not in med.lower()]
        df = df[df['medication'].isin(meds)].copy()
        df.loc[df['dose_given_unit'] == 'mcg', 'dose_given'] = df.loc[df['dose_given_unit'] == 'mcg',
                                                                      'dose_given'] / 1000
        df = df[['hadm_id', 'charttime', 'dose_given']]

    return df
