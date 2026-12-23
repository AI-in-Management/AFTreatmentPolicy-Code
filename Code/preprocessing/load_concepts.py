import numpy as np
import pandas as pd
import json
import sys
from pathlib import Path

PREPROCESSING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PREPROCESSING_DIR.parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / 'data'
if str(PREPROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_DIR))

from calculate_concepts import calculate_concept
from callbacks import (
    apply_map, compute_duration, convert_duration, convert_unit, cpap_miiv,
    drug_rate_per_kg_aumc, iv_rate, oral_rate, prescriptions, relative_value,
)
from helper import (
    aggregate_non_duplicate_strings, calculate_duration, find_basic_concepts,
    ms_to_h, s_to_h,
)


_SAFE_AUMC_FILTER_CALLBACKS = {
    None,
    'apply_map',
    'apply_true_map',
    'compute_duration',
    'convert_duration',
    'convert_unit',
    'cpap',
    'cv',
    'death_aumc',
    'drug_rate_per_kg_aumc',
    'dur',
    'hemofilt',
    'hry',
    'iv_rate',
    'mech_vent',
    'oral_rate',
    'prescriptions',
    'vgcs',
}


def _filter_values(value):
    """Normalize literal concept IDs, returning None for unsafe/non-literal values."""
    if isinstance(value, (list, tuple, set, np.ndarray, pd.Index)):
        values = list(value)
    elif isinstance(value, (str, int, float, np.integer, np.floating)):
        values = [value]
    else:
        return None
    if any(isinstance(item, (list, tuple, set, dict, np.ndarray)) for item in values):
        return None
    return values


def _aumc_table_value_filters(concept_dict, basic_concepts):
    """Build safe table-level value filters for the requested AUMC concepts."""
    candidates = {}
    unsafe_tables = set()
    for concept in basic_concepts:
        for source_spec in concept_dict[concept]['sources']['aumc']:
            table = source_spec['table']
            sub_var = source_spec.get('sub_var')
            values = _filter_values(source_spec.get('ids'))
            callback = source_spec.get('callback', [None])
            callback_name = callback[0]

            if sub_var is None or values is None:
                unsafe_tables.add(table)
                continue
            if callback_name == 'relative_value':
                comparison_values = _filter_values(callback[1] if len(callback) > 1 else None)
                if comparison_values is None:
                    unsafe_tables.add(table)
                    continue
                values.extend(comparison_values)
            elif callback_name not in _SAFE_AUMC_FILTER_CALLBACKS:
                unsafe_tables.add(table)
                continue

            if table in candidates and candidates[table][0] != sub_var:
                unsafe_tables.add(table)
                continue
            candidates.setdefault(table, (sub_var, set()))[1].update(values)

    return {
        table: (sub_var, sorted(values))
        for table, (sub_var, values) in candidates.items()
        if table not in unsafe_tables
    }


def load_concept(source,
                 stay_ids=None,
                 concepts=[],
                 predictors=[],
                 time_lower_bound=1e99,
                 time_upper_bound=0,
                 group_duplicates=True,
                 adm_time='first_hr',
                 aumc_care_type=['IC', 'IC&MC', 'MC&IC'],
                 path=None,
                 verbose=True):
    """
    Universal function to load concepts from different data sources.
    Args:
        source: String of data source, currently implemented: AmsterdamUMCdb (aumc) and MIMIC-IV (miiv).
        concepts: String or list of concepts to be loaded.
        predictors: String or list of predictors used as either confounders and/or effect modifiers.
        time_lower_bound: Integer for hours of data to be included before ICU admission.
        time_upper_bound: Integer for hours of data to be included after ICU discharge.
        group_duplicates: Boolean whether to group measurements with duplicated timestamps.
        adm_time: String of timepoint of admission to be used for time calculations, either 'first_hr' or 'admission'.
        aumc_care_type: List of considered types of care units for the AmsterdamUMCdb.
        path: String of path where data is stored.
    Returns:
        Dataframe with loaded concepts.
    """

    if path is None:
        path = DEFAULT_DATA_PATH
    path = Path(path).expanduser().resolve().as_posix().rstrip('/') + '/'

    # Load concept dictionary
    with open(Path(__file__).with_name("concept-dict-python.json"), "r", encoding="utf-8") as fp:
        concept_dict = json.load(fp)

    # Change format of concepts/predictors if only single concept/predictor is requested as type str
    if type(concepts) == str:
        concepts = [concepts]
    if type(predictors) == str:
        predictors = [predictors]

    # Define intime and outtime columns depending on adm_time
    if adm_time == 'first_hr':
        intime = 'intime'
        outtime = 'outtime'
        los = 'los'
    elif adm_time == 'admission':
        intime = 'adm_time'
        outtime = 'dis_time'
        los = 'los_adm'
    else:
        raise ValueError(f'Unknown adm_time: {adm_time}.')

    # Check if in concepts/predictors is a concept which consists of subconcepts
    basic_concepts, concepts_with_subconcepts = find_basic_concepts(concept_dict, concepts)
    basic_predictors, predictors_with_subconcepts = find_basic_concepts(concept_dict, predictors)
    basics_unique = np.unique(basic_concepts + basic_predictors)
    table_value_filters = {}
    if source == 'aumc':
        table_value_filters = _aumc_table_value_filters(concept_dict, basics_unique)

    # Init tables dictionary and add adm_info
    tables = {}
    tables['adm_info'] = pd.read_parquet(f'{path}{source}/reduced/adm_info.parquet')
    # Add icustays (miiv) and admissions (aumc) tables to tables dictionary as well as adm_info
    if source == 'miiv':
        tables['icustays'] = pd.read_parquet(f'{path}{source}/reduced/icustays.parquet')
    elif source == 'aumc':
        df_admissions = pd.read_parquet(f'{path}{source}/reduced/admissions.parquet')
        df_admissions = df_admissions[df_admissions['location'].isin(aumc_care_type)].copy()
        tables['admissions'] = df_admissions
        adm_info = tables['adm_info'].copy()
        adm_info = adm_info[adm_info['stay_id'].isin(df_admissions['admissionid'].unique())].copy()
        tables['adm_info'] = adm_info
    else:
        raise ValueError(f'Unknown source: {source}.')
    for concept in basics_unique:
        for dict_ in concept_dict[concept]['sources'][source]:
            table = dict_['table']
            if table not in tables.keys():
                parquet_filters = []
                if source == 'aumc' and stay_ids is not None:
                    # AUMC reduced event tables are keyed and physically ordered by
                    # admissionid. Push the already-requested cohort restriction into
                    # the Parquet scan instead of materializing hundreds of millions
                    # of unrelated rows and filtering them below.
                    selected_ids = list(pd.Index(stay_ids).dropna().unique())
                    parquet_filters.append(('admissionid', 'in', selected_ids))
                if table in table_value_filters:
                    sub_var, values = table_value_filters[table]
                    parquet_filters.append((sub_var, 'in', values))
                read_kwargs = {'filters': parquet_filters} if parquet_filters else {}
                tables[table] = pd.read_parquet(
                    f'{path}{source}/reduced/{table}.parquet', **read_kwargs
                )


    # Define length of output for printing loading bar
    len_total_concepts = len(basic_concepts) + len(basic_predictors) \
                       + len(concepts_with_subconcepts) + len(predictors_with_subconcepts)
    length_of_output = int(110 / len_total_concepts)

    df_concepts = pd.DataFrame(index=pd.MultiIndex(levels=[[],[]], codes=[[],[]], names=['stay_id', 'time']))
    df_predictors = pd.DataFrame(index=pd.MultiIndex(levels=[[], []], codes=[[], []], names=['stay_id', 'time']))
    for type_of_concept, basics in zip(['concepts', 'predictors'],
                                       [basic_concepts, basic_predictors]):
        for idx, concept in enumerate(basics):
            if type_of_concept == 'concepts':
                base_len = 0
            elif type_of_concept == 'predictors':
                base_len = len(basic_concepts)
            if verbose:
                print(concept, end=' ')
            df_list = []
            concept_dict_ = concept_dict[concept]
            for concept_dict_source in concept_dict_['sources'][source]:
                table = concept_dict_source['table']
                df_concept = tables[table].copy()
                if stay_ids is not None:
                    if source == 'miiv':
                        if 'stay_id' in df_concept.columns:
                            df_concept = df_concept[df_concept['stay_id'].isin(stay_ids)].copy()
                        elif 'hadm_id' in df_concept.columns:
                            icustays = tables['icustays'].copy()
                            hadm_ids = icustays[icustays['stay_id'].isin(stay_ids)]['hadm_id'].unique()
                            df_concept = df_concept[df_concept['hadm_id'].isin(hadm_ids)].copy()
                        elif 'subject_id' in df_concept.columns:
                            icustays = tables['icustays'].copy()
                            subject_ids = icustays[icustays['stay_id'].isin(stay_ids)]['subject_id'].unique()
                            df_concept = df_concept[df_concept['subject_id'].isin(subject_ids)].copy()
                        else:
                            print(concept)
                            break
                    elif source == 'aumc':
                        df_concept = df_concept[df_concept['admissionid'].isin(stay_ids)].copy()
                    else:
                        raise ValueError(f'Unknown source: {source}.')
                try:
                    sub_var = concept_dict_source['sub_var']
                    ids = concept_dict_source['ids']
                    if type(ids) == int:
                        ids = [ids]
                    df_concept = df_concept[df_concept[sub_var].isin(ids)].copy()
                except:
                    pass
                try:
                    val_var = concept_dict_source['val_var']
                except:
                    pass

                # Check whether a callback is present and apply it
                if 'callback' in concept_dict_source.keys():
                    callback = concept_dict_source['callback']
                    callback_name = callback[0]
                    if callback_name == 'convert_unit':
                        df_concept = convert_unit(df_concept, callback[1], callback[2], callback[3])
                    elif callback_name == 'compute_duration':
                        df_concept = df_concept.groupby(['stay_id',
                                                         'linkorderid']).apply(compute_duration).reset_index()
                    elif callback_name == 'convert_duration':
                        df_concept = convert_duration(df_concept)
                    elif callback_name == 'apply_map':
                        df_concept = apply_map(df_concept, callback[1], val_var)
                    elif callback_name == 'relative_value':
                        comparison_ids = callback[1]
                        df_comparison_concept = tables[table].copy()
                        df_comparison_concept = df_comparison_concept[df_comparison_concept[sub_var] \
                                                                      .isin(comparison_ids)].copy()
                        df_concept = relative_value(df_concept, df_comparison_concept, callback[2], type_of_concept)
                    elif callback_name == 'death_aumc':
                        adm_info = tables['adm_info'].copy()
                        df_concept = df_concept.merge(adm_info[['stay_id', intime, outtime]], left_on='admissionid',
                                                      right_on='stay_id').drop('stay_id', axis=1)
                        df_concept.loc[df_concept['dateofdeath'] < df_concept[outtime], 'dateofdeath'] = \
                            df_concept.loc[df_concept['dateofdeath'] < df_concept[outtime], outtime]
                        df_concept['death'] = ms_to_h(df_concept['dateofdeath'] - df_concept[intime])
                    elif callback_name == 'death_miiv':
                        adm_info = tables['adm_info'].copy()
                        df_concept = df_concept[['deathtime', 'hadm_id']].merge(adm_info[['stay_id', 'hadm_id',
                                                                                          intime, outtime]],
                                                                                left_on='hadm_id', right_on='hadm_id')
                        df_concept.loc[df_concept['deathtime'] < df_concept[outtime], 'deathtime'] = \
                            df_concept.loc[df_concept['deathtime'] < df_concept[outtime], outtime]
                        df_concept['death'] = s_to_h((pd.to_datetime(df_concept['deathtime']) -
                                               pd.to_datetime(df_concept[intime])).dt.total_seconds())
                        df_concept = df_concept.drop('hadm_id', axis=1)
                    elif callback_name == 'death_miiv_1year':
                        df_concept = df_concept.rename({'dod': 'charttime'}, axis=1)
                    elif callback_name == 'drug_rate_per_kg_aumc':
                        admissions = tables['admissions'].copy()
                        df_concept = drug_rate_per_kg_aumc(df_concept, admissions, callback[1])
                        df_concept = df_concept.dropna(subset=['rate'])
                    elif callback_name == 'mech_vent' or callback_name == 'cpap':
                        if source == 'aumc':
                            df_concept = convert_duration(df_concept)
                        elif source == 'miiv':
                            if callback_name == 'mech_vent':
                                df_concept['duration'] = s_to_h((pd.to_datetime(df_concept['endtime'])
                                                          - pd.to_datetime(df_concept['starttime'])).dt.total_seconds())
                            elif callback_name == 'cpap':
                                icustays = tables['icustays'].copy()
                                df_concept = df_concept.merge(icustays[['stay_id', intime, outtime]],
                                                              left_on='stay_id', right_on='stay_id')
                                df_concept = cpap_miiv(df_concept)
                        df_concept['itemid'] = df_concept['itemid'].astype(str)
                        df_concept = apply_map(df_concept, callback[1], sub_var)
                        df_concept = df_concept.rename({'duration': concept,
                                                        'itemid': concept+'_type',
                                                        'value': 'value1'}, axis=1)
                    elif callback_name == 'apply_true_map':
                        #if concept == 'abx':
                        df_concept = apply_map(df_concept, ids, val_var)
                        df_concept = df_concept.rename({'itemid': 'itemid1', 'duration': 'duration2'}, axis=1)
                        try:
                            df_concept = df_concept.drop('rate', axis=1)
                        except:
                            pass
                    elif callback_name == 'samp_miiv':
                        df_concept['itemid1'] = df_concept['org_itemid'].transform(lambda x: False if
                                                                                   np.isnan(x) else True)
                        df_concept = df_concept[~df_concept[['hadm_id', 'charttime']].duplicated()]
                    elif callback_name == 'abx_miiv':
                        drug_names = list(tables['prescriptions'].drug.dropna().unique())
                        abx_names = [drug for abx_name in concept_dict_source['ids']
                                     for drug in drug_names if abx_name in drug.lower()]
                        df_concept = apply_map(df_concept, abx_names, val_var)
                        df_concept = df_concept[df_concept['drug'] == 1]
                        df_concept = df_concept.rename({'drug': 'itemid1'}, axis=1)
                    elif callback_name == 'vgcs':
                        if source == 'miiv':
                            if concept == 'ett_gcs':
                                df_concept = df_concept[df_concept[val_var] == 0]
                            elif concept == 'vgcs':
                                df_concept = df_concept[df_concept[val_var] != 0]
                            else:
                                pass
                        else:
                            df_concept = apply_map(df_concept, callback[1], val_var)
                            df_concept = df_concept[df_concept[val_var].astype(str).str.isdigit()]
                            df_concept[val_var] = df_concept[val_var].astype(int)
                    elif callback_name == 'hry':
                        df_concept = df_concept.drop('valuenum', axis=1).rename({'value': 'valuenum'}, axis=1)
                    elif callback_name == 'cv':
                        df_concept = df_concept.drop('value', axis=1)
                        df_concept['valuenum'] = 1
                    elif callback_name == 'oral_rate':
                        df_concept = oral_rate(df_concept, source, concept)
                    elif callback_name == 'iv_rate':
                        df_concept = iv_rate(df_concept, source, concept)
                    elif callback_name == 'prescriptions':
                        df_concept = prescriptions(df_concept, concept_dict[concept]['sources'][source][0]['stop_var'])
                    elif callback_name == 'dur':
                        if source == 'aumc':
                            try:
                                admissions = tables['admissions'].copy()
                                df_concept = drug_rate_per_kg_aumc(df_concept, admissions, callback[1])
                                df_concept = df_concept.dropna(subset=['rate'])
                            except:
                                df_concept = df_concept.rename({'duration': 'duration1',
                                                                'administered': concept}, axis=1)
                        else:
                            df_concept['duration1'] = calculate_duration(df_concept)
                            if concept in ['nacl', 'ringer_lact']:
                                df_concept = df_concept.drop('rate', axis=1).rename({'amount': 'rate'}, axis=1)
                        df_concept['duration1'] = df_concept['duration1'] / 60
                    elif callback_name == 'hemofilt':
                        if source == 'aumc':
                            df_concept = convert_duration(df_concept)
                        elif source == 'miiv':
                            df_concept['duration'] = s_to_h((pd.to_datetime(df_concept['endtime'])
                                                      - pd.to_datetime(df_concept['starttime'])).dt.total_seconds())
                    elif callback_name == 'age_miiv':
                        icustays = tables['icustays'].copy()
                        df_merged = icustays[['stay_id', 'subject_id',
                                              'intime']].merge(df_concept[['subject_id', 'anchor_age', 'anchor_year']],
                                                               left_on='subject_id', right_on='subject_id')
                        df_merged['inyear'] = df_merged['intime'].apply(lambda x: x[:4])
                        df_merged['year_diff'] = df_merged['inyear'].astype(int) - df_merged['anchor_year']
                        df_merged['age'] = df_merged['anchor_age'] + df_merged['year_diff']
                        df_concept = df_merged[['stay_id', 'age']].copy()
                    else:
                        raise NotImplementedError(f'Callback {callback} is not implemented yet.')
                else:
                    callback_name = None

                # Define all possible time columns
                # Depending on loading concept for concept or predictor,
                # time_columns includes time columns for time of measurement (concept) or time of
                # availability of measurement (predictor)
                if type_of_concept == 'predictors':
                    if table == 'labevents' or table == 'outputevents':
                        time_columns = ['storetime', 'starttime', 'start', 'measuredat']
                    else:
                        # For vital signs recorded at the bedside use the measuredat time value for aumc data
                        if concept in ['hr', 'sbp', 'dbp', 'map', 'spo2', 'temp', 'resp', 'etco2', 'fio2', 'peep_set']:
                            time_columns = ['charttime', 'starttime', 'start', 'measuredat']
                        else:
                            time_columns = ['charttime', 'starttime', 'start', 'registeredat']
                else:
                    if source == 'aumc' and table == 'procedureorderitems':
                        time_columns = ['charttime', 'starttime', 'start', 'registeredat']
                    else:
                        time_columns = ['charttime', 'starttime', 'start', 'measuredat']
                # Filter time column from concept dataframe
                time_column = [i for i in df_concept.columns if i in time_columns]
                assert len(time_column) <= 1, 'Multiple possible time variables found in data frame column.'
                try:
                    time_column = time_column[0]
                except:
                    time_column = None

                # Drop value column for miiv data
                if source == 'miiv':
                    if table != 'outputevents':
                        try:
                            df_concept = df_concept.drop('value', axis=1)
                        except:
                            pass

                # Rename columns in concept dataframe to a uniform names across data sources
                df_concept.rename({time_column: 'time',
                                   'admissionid': 'stay_id',
                                   'valuenum': 'value'}, axis=1, inplace=True)

                # Transform time to hours since ICU admission
                if source == 'aumc' and time_column is not None:
                    adm_info = tables['adm_info'].copy()
                    df_concept = df_concept.merge(adm_info, left_on='stay_id', right_on='stay_id')
                    if adm_time == 'first_hr':
                        df_concept['time'] = ms_to_h(df_concept['time'] - df_concept[intime])
                    elif adm_time == 'admission':
                        df_concept['time'] = ms_to_h(df_concept['time'] - df_concept['adm_time'])
                    else:
                        raise ValueError(f'Unknown adm_time {adm_time}.')
                elif source == 'miiv' and time_column is not None:
                    adm_info = tables['adm_info'].copy()
                    if table == 'labevents' or table == 'microbiologyevents' or table == 'prescriptions' \
                            or table == 'emar_merged':
                        df_concept = df_concept.merge(adm_info, left_on='hadm_id', right_on='hadm_id')
                    elif table == 'patients':
                        df_concept = df_concept.merge(adm_info, left_on='subject_id', right_on='subject_id')
                    else:
                        df_concept = df_concept.merge(adm_info, left_on='stay_id', right_on='stay_id')

                    df_concept = df_concept.rename({'stay_id_y': 'stay_id'}, axis=1)
                    df_concept['time'] = s_to_h((pd.to_datetime(df_concept['time']) -
                                          pd.to_datetime(df_concept[intime])).dt.total_seconds())
                    if 'endtime' in df_concept.columns and (concept.endswith('_rate') or concept.endswith('_ind')):
                        df_concept['end'] = s_to_h((pd.to_datetime(df_concept['endtime']) -
                                             pd.to_datetime(df_concept[intime])).dt.total_seconds())
                    if concept == 'death_1year':
                        df_concept = df_concept.rename({'time': 'death_1year'}, axis=1)
                        df_concept['time'] = 0
                df_list.append(df_concept)

            df_concept = pd.concat(df_list)

            if time_column is not None:
                # Remove data points where time < -time_lower_bound and time > los + time_upper_bound
                df_concept = df_concept[(df_concept['time'] >= -time_lower_bound)
                                        & (df_concept['time'] <= df_concept[los] + time_upper_bound)]

                # Rename columns
                df_concept = df_concept.rename({'value': concept,
                                                'duration': concept,
                                                'rate': concept,
                                                'itemid1': concept,
                                                'dose_given': concept,
                                                'duration1': 'duration'}, axis=1)
            else:
                df_concept = df_concept.rename({'anchor_age': 'age',
                                                'agegroup': 'age',
                                                'gender': 'sex',
                                                'heightgroup': 'height',
                                                'weightgroup': 'weight',
                                                'specialty': 'adm',
                                                'curr_service': 'adm',
                                                los: 'los_icu'}, axis=1)
                if source == 'miiv':
                    icustays = tables['icustays'].copy()
                    if 'hadm_id' in df_concept.columns or 'stay_id' in df_concept.columns:
                        if concept == 'adm':
                            df_concept = df_concept.merge(icustays, left_on='hadm_id', right_on='hadm_id')
                            df_concept_not_duplicated = df_concept[~df_concept['stay_id'].duplicated(keep=False)].copy()
                            df_concept_duplicated = df_concept[df_concept['stay_id'].duplicated(keep=False)].copy()
                            df_concept_duplicated['time_diff'] = (pd.to_datetime(df_concept_duplicated[intime])
                                                      - pd.to_datetime(df_concept_duplicated['transfertime'])).abs()
                            df_concept_duplicated = df_concept_duplicated.loc[df_concept_duplicated \
                                .groupby('stay_id')['time_diff'].idxmin()]
                            df_concept = pd.concat([df_concept_not_duplicated, df_concept_duplicated])
                        else:
                            df_concept = df_concept.merge(icustays[['hadm_id', 'stay_id']])
                    else:
                        df_concept = df_concept.merge(icustays[['subject_id', 'stay_id']])
                df_concept['time'] = 0

            # Merge df_concept with adm_info to only use the stay ids which are included in df_concept and
            # have heart rate measurement for definition of start and end of ICU stay if adm_time is 'first_hr'
            if adm_time == 'first_hr':
                adm_info = tables['adm_info'].copy()
                df_concept = df_concept.merge(adm_info[['stay_id', 'los']], right_on='stay_id', left_on='stay_id')

            # Select only relevant columns
            if 'mech_vent_type' in df_concept.columns:
                df_concept = df_concept[['stay_id', 'time', concept, 'mech_vent_type']]
            elif 'cpap_type' in df_concept.columns:
                df_concept = df_concept[['stay_id', 'time', concept, 'cpap_type']]
            elif '_iv' in concept or concept in ['dobu', 'dopa', 'epi', 'milri', 'norepi', 'vaso', 'nacl', 'ringer_lact'] \
                or callback_name == 'prescriptions':
                df_concept = df_concept[['stay_id', 'time', concept, 'duration']]
                df_concept = df_concept.rename({'duration': concept+'_duration'}, axis=1)
            else:
                df_concept = df_concept[['stay_id', 'time', concept]]

            # Remove outliers as defined by min and max values in concept-dict
            if 'min' in concept_dict_.keys():
                df_concept = df_concept[df_concept[concept] >= concept_dict_['min']]
            if 'max' in concept_dict_.keys():
                df_concept = df_concept[df_concept[concept] <= concept_dict_['max']]

            # Set index as a multiindex of stay_id and time
            df_concept = df_concept.sort_values(['stay_id', 'time']).set_index(['stay_id', 'time'])
            df_concept = df_concept.dropna()

            # Average values for duplicated timestamps
            if df_concept.index.has_duplicates and group_duplicates:
                if len(df_concept.index.get_level_values('time').unique()) == 1:
                    raise AssertionError('There are duplicated timestamps but only one unique timestamp.')
                elif concept == 'urine':
                    df_concept = df_concept.groupby(axis=0, level=['stay_id', 'time']).sum()
                elif concept == 'mech_vent' or concept == 'cpap' or concept.endswith('_rate') \
                        or concept.endswith('_ind') or callback_name == 'prescriptions':
                    df_concept = df_concept.groupby(axis=0, level=['stay_id', 'time']).max()
                elif concept == 'hry':
                    df_concept = df_concept.groupby(axis=0, level=['stay_id',
                                                                   'time']).agg(aggregate_non_duplicate_strings)
                elif concept.endswith('_iv'):
                    pass
                else:
                    df_concept = df_concept.groupby(axis=0, level=['stay_id', 'time']).median()

            # Join with general dataframes
            if type_of_concept == 'concepts':
                df_concepts = df_concepts.join(df_concept, how='outer')
            elif type_of_concept == 'predictors':
                df_predictors = df_predictors.join(df_concept, how='outer')
            else:
                raise ValueError(f'Unknown type of concept: {type_of_concept}.')
            if verbose:
                print("\r", f'{int(((idx+1+base_len)/len_total_concepts)*100)}%',
                      '='*(idx+1+base_len)*length_of_output, end='')

    # Release memory from tables
    del tables

    # Add concepts composed by subconcepts to respective dataframe
    for idx_new, concept in enumerate(reversed(concepts_with_subconcepts)):
        if verbose:
            print(concept, end=' ')
        df_concepts[concept] = calculate_concept(df_concepts, concept)
        if verbose:
            print("\r", f'{int(((idx + 2 + base_len + idx_new) / len_total_concepts) * 100)}%',
                  '=' * (idx + 1 + base_len + idx_new) * length_of_output, end='')
    for idx_new, concept in enumerate(reversed(predictors_with_subconcepts)):
        if verbose:
            print(concept, end=' ')
        df_predictors[concept] = calculate_concept(df_predictors, concept)
        if verbose:
            print("\r", f'{int(((idx + 2 + base_len + idx_new) / len_total_concepts) * 100)}%',
                  '=' * (idx + 1 + base_len + idx_new) * length_of_output, end='')

    predictors_in_concepts = [i for i in predictors if i in df_concepts.columns]
    return df_concepts.drop(predictors_in_concepts, axis=1).join(df_predictors[predictors], how='outer')
