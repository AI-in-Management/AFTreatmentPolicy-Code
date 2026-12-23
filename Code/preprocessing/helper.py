"""Shared table readers, unit conversions and concept aggregation helpers."""
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / 'data'


def read_data(name, nrows=None, cols=None, file_ending=None):
    data_path = DATA_PATH.as_posix().rstrip('/') + '/'

    # Concept dict
    if name == 'concept_dict':
        with open(Path(__file__).with_name("concept-dict-python.json"), "r", encoding="utf-8") as fp:
            df = json.load(fp)

    elif name == 'concept_dict_r':
        with open(DATA_PATH / "concept-dict.json", "r", encoding="utf-8") as fp:
            df = json.load(fp)

    # Aumc files
    elif name == 'dic':
        df = pd.read_csv(data_path+'aumc/AmsterdamUMCdb-v1.0.2/dictionary.csv')
    elif name == 'adm_info_aumc':
        df = pd.read_parquet(data_path+'aumc/reduced/adm_info.parquet')
    elif name == 'admissions':
        df = pd.read_csv(data_path+'aumc/AmsterdamUMCdb-v1.0.2/admissions.csv', encoding='latin-1')
    elif name == 'num_raw':
        df = pd.read_csv(data_path+'aumc/AmsterdamUMCdb-v1.0.2/numericitems.csv', encoding='latin-1', nrows=nrows,
                         usecols=['admissionid', 'itemid', 'value', 'measuredat', 'registeredat'])
    elif name == 'list_raw':
        df = pd.read_csv(data_path+'aumc/AmsterdamUMCdb-v1.0.2/listitems.csv', encoding='latin-1', nrows=nrows,
                         )
    elif name == 'free_raw':
        df = pd.read_csv(data_path+'aumc/AmsterdamUMCdb-v1.0.2/freetextitems.csv', encoding='latin-1', nrows=nrows,
                         usecols=cols)
    elif name == 'drugs_raw':
        df = pd.read_csv(data_path+'aumc/AmsterdamUMCdb-v1.0.2/drugitems.csv', encoding='latin-1', nrows=nrows,
                         usecols=cols)
    elif name == 'process_raw':
        df = pd.read_csv(data_path+'aumc/AmsterdamUMCdb-v1.0.2/processitems.csv', encoding='latin-1', nrows=nrows,
                         usecols=cols)
    elif name == 'proc_raw':
        df = pd.read_csv(data_path+'aumc/AmsterdamUMCdb-v1.0.2/procedureorderitems.csv', encoding='latin-1',
                         nrows=nrows, usecols=cols)
    elif name == 'num':
        df = pd.read_parquet(data_path+'aumc/reduced/numericitems.parquet')
    elif name == 'drugs':
        df = pd.read_parquet(data_path+'aumc/reduced/drugitems.parquet')
    elif name == 'list':
        df = pd.read_parquet(data_path+'aumc/reduced/listitems.parquet')
    elif name == 'process':
        df = pd.read_parquet(data_path+'aumc/reduced/processitems.parquet')
    elif name == 'proc':
        df = pd.read_parquet(data_path+'aumc/reduced/procedureorderitems.parquet')

    # Miiv files
    elif name == 'adm_info_miiv':
        df = pd.read_parquet(data_path+'miiv/reduced/adm_info.parquet')
    elif name == 'items':
        df = pd.read_csv(data_path+'miiv/icu/d_items.csv')
    elif name == 'icustays':
        df = pd.read_csv(data_path+'miiv/icu/icustays.csv')
    elif name == 'chart_raw':
        df = pd.read_csv(data_path+'miiv/icu/chartevents.csv', nrows=nrows,
                         usecols=['hadm_id', 'stay_id', 'charttime', 'itemid', 'value', 'valuenum', 'valueuom'])
    elif name == 'inp_raw':
        df = pd.read_csv(data_path+'miiv/icu/inputevents.csv', nrows=nrows, usecols=cols)
    elif name == 'out_raw':
        df = pd.read_csv(data_path+'miiv/icu/outputevents.csv', nrows=nrows, usecols=cols)
    elif name == 'procedure_raw':
        df = pd.read_csv(data_path+'miiv/icu/procedureevents.csv', nrows=nrows, usecols=cols)
    elif name == 'chart':
        df = pd.read_parquet(data_path+'miiv/reduced/chartevents.parquet')
    elif name == 'inp':
        df = pd.read_parquet(data_path+'miiv/reduced/inputevents.parquet')
    elif name == 'out':
        df = pd.read_parquet(data_path+'miiv/reduced/outputevents.parquet')
    elif name == 'procedure':
        df = pd.read_parquet(data_path+'miiv/reduced/procedureevents.parquet')
    elif name == 'admissions_miiv':
        df = pd.read_csv(data_path+'miiv/hosp/admissions.csv')
    elif name == 'patients':
        df = pd.read_csv(data_path+'miiv/hosp/patients.csv')
    elif name == 'transfers':
        df = pd.read_csv(data_path+'miiv/hosp/transfers.csv')
    elif name == 'services':
        df = pd.read_csv(data_path+'miiv/hosp/services.csv')
    elif name == 'd_icd':
        df = pd.read_csv(data_path+'miiv/hosp/d_icd_diagnoses.csv')
    elif name == 'd_lab':
        df = pd.read_csv(data_path + 'miiv/hosp/d_labitems.csv')
    elif name == 'lab_raw':
        df = pd.read_csv(data_path+'miiv/hosp/labevents.csv', nrows=nrows, usecols=['hadm_id', 'itemid', 'charttime',
                                                                                    'valuenum', 'valueuom',
                                                                                    'storetime'])
    elif name == 'emar_raw':
        df = pd.read_csv(data_path+'miiv/hosp/emar.csv', nrows=nrows, usecols=cols)
    elif name == 'emar_detail_raw':
        df = pd.read_csv(data_path+'miiv/hosp/emar_detail.csv', nrows=nrows, usecols=cols)
    elif name == 'pres_raw':
        df = pd.read_csv(data_path+'miiv/hosp/prescriptions.csv', nrows=nrows, usecols=cols)
    elif name == 'phar_raw':
        df = pd.read_csv(data_path+'miiv/hosp/pharmacy.csv', nrows=nrows, usecols=cols)
    elif name == 'poe_raw':
        df = pd.read_csv(data_path + 'miiv/hosp/poe.csv', nrows=nrows, usecols=cols)
    elif name == 'micro_raw':
        df = pd.read_csv(data_path+'miiv/hosp/microbiologyevents.csv', nrows=nrows, usecols=cols)
    elif name == 'icd_raw':
        df = pd.read_csv(data_path+'miiv/hosp/diagnoses_icd.csv', nrows=nrows, usecols=cols)
    elif name == 'lab':
        df = pd.read_parquet(data_path+'miiv/reduced/labevents.parquet')
    elif name == 'emar':
        df = pd.read_parquet(data_path+'miiv/reduced/emar.parquet')
    elif name == 'd_emar':
        df = pd.read_parquet(data_path+'miiv/reduced/emar_detail.parquet')
    elif name == 'pres':
        df = pd.read_parquet(data_path+'miiv/reduced/prescriptions.parquet')
    elif name == 'phar':
        df = pd.read_parquet(data_path+'miiv/reduced/pharmacy.parquet')
    elif name == 'micro':
        df = pd.read_parquet(data_path+'miiv/reduced/microbiologyevents.parquet')
    elif name == 'icd':
        df = pd.read_parquet(data_path+'miiv/reduced/diagnoses_icd.parquet')
    elif name == 'emar_merged':
        df = pd.read_parquet(data_path+'miiv/reduced/emar_merged.parquet')
    elif name == 'df_miiv':
        df = pd.read_parquet(data_path+f'final/df_miiv_{file_ending}.parquet')
    elif name == 'df_aumc':
        df = pd.read_parquet(data_path+f'final/df_aumc_{file_ending}.parquet')

    return df


def ms_to_h(df):
    """
    Transforms data series from milliseconds to hours.
    """
    df = df / 1000 / 3600

    return df


def s_to_h(df):
    """
    Transforms data series from seconds to hours.
    """
    df = df / 3600

    return df


def calculate_duration(df, startcol='starttime', endcol='endtime'):
    """
    Calculates duration in minutes.
    """
    duration = (pd.to_datetime(df[endcol]) - pd.to_datetime(df[startcol])).dt.total_seconds() / 60

    return duration


def find_basic_concepts(concept_dict, concepts):
    """
    Finds all basic concepts which are part of the concepts in 'concepts' list.
    Returns all required basics concepts and concepts which consist of basic concepts.
    """
    if concepts is None:
        concepts = []
    concepts_copy = concepts.copy()
    concepts_with_subconcepts = []
    for concept in concepts_copy:
        if len(concept) == 1:
            continue
        if 'concepts' in concept_dict[concept].keys():
            concepts_with_subconcepts.append(concept)
            new_concept = concept_dict[concept]['concepts']
            if type(new_concept) == str:
                new_concept = [new_concept]
            concepts_copy.extend(new_concept)
    basic_concepts = list(set(concepts_copy) - set(concepts_with_subconcepts))

    return basic_concepts, concepts_with_subconcepts


def aggregate_non_duplicate_strings(x):
    if len(x.unique()) == 1:
        return [x.iloc[0]]
    else:
        return list(x)
