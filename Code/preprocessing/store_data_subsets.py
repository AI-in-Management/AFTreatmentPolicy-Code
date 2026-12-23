"""Build the reduced tables needed for the manuscript from licensed CSV exports."""
from pathlib import Path
import json
import sys
import yaml
import pandas as pd
from helper import DATA_PATH, PROJECT_ROOT, ms_to_h, s_to_h

sys.path.insert(0, str(PROJECT_ROOT / "Code/analysis"))
from cohort_tables import required_local_tables


if __name__ == "__main__":
    path_raw_data = DATA_PATH.as_posix() + "/"
    with Path(__file__).with_name("concept-dict-python.json").open(encoding="utf-8") as fp:
        concept_dict = json.load(fp)
    config = yaml.safe_load((PROJECT_ROOT / "Code/config/config.yaml").read_text(encoding="utf-8"))
    required = set(required_local_tables(config, concept_dict))
    for path in required:
        path.parent.mkdir(parents=True, exist_ok=True)

    # Initialize dictionary for table ID mapping
    table_id_map = {
        'miiv': {
            'chartevents': {
                'ids': [],
                'directory': 'icu',
                'columns': ['hadm_id', 'stay_id', 'charttime', 'itemid', 'value', 'valuenum', 'valueuom']
            },
            'inputevents': {
                'ids': [],
                'directory': 'icu',
                'columns': ['hadm_id', 'stay_id', 'starttime', 'endtime', 'itemid', 'amount', 'amountuom',
                            'linkorderid', 'rate', 'rateuom', 'patientweight', 'totalamount', 'totalamountuom']
            },
            'outputevents': {
                'ids': [],
                'directory': 'icu',
                'columns': ['hadm_id', 'stay_id', 'charttime', 'storetime', 'itemid', 'value', 'valueuom']
            },
            'procedureevents': {
                'ids': [],
                'directory': 'icu',
                'columns': ['hadm_id', 'stay_id', 'starttime', 'endtime', 'itemid', 'value', 'valueuom']
            },
            'labevents': {
                'ids': [],
                'directory': 'hosp',
                'columns': ['hadm_id', 'itemid', 'charttime', 'valuenum', 'valueuom', 'storetime']
            },
            'emar': {
                'ids': [],
                'directory': 'hosp',
                'columns': ['hadm_id', 'emar_id', 'pharmacy_id', 'charttime', 'medication', 'event_txt']
            },
            'emar_detail': {
                'ids': [],
                'directory': 'hosp',
                'columns': ['emar_id', 'administration_type', 'dose_given', 'dose_given_unit']
            },
            'pharmacy': {
                'ids': [],
                'directory': 'hosp',
                'columns': ['pharmacy_id', 'disp_sched', 'route']
            },
            'prescriptions': {
                'ids': [],
                'directory': 'hosp',
                'columns': ['hadm_id', 'pharmacy_id', 'drug', 'starttime', 'stoptime', 'dose_val_rx']
            },
            'microbiologyevents': {
                'directory': 'hosp',
                'columns': ['hadm_id', 'charttime', 'org_itemid']
            }
        },
        'aumc': {
            'drugitems': {
                'ids': [],
                'directory': 'AmsterdamUMCdb-v1.0.2',
                'columns': ['admissionid', 'itemid', 'doserateperkg','orderid', 'ordercategoryid', 'administered',
                            'administeredunit', 'start', 'duration', 'dose']
            },
            'listitems': {
                'ids': [],
                'directory': 'AmsterdamUMCdb-v1.0.2',
                'columns': ['admissionid', 'itemid', 'value', 'measuredat', 'registeredat']
            },
            'numericitems': {
                'ids': [],
                'directory': 'AmsterdamUMCdb-v1.0.2',
                'columns': ['admissionid', 'itemid', 'value', 'measuredat', 'registeredat']
            },
            'procedureorderitems': {
                'ids': [],
                'directory': 'AmsterdamUMCdb-v1.0.2',
                'columns': ['admissionid', 'itemid', 'registeredat']
            },
            'processitems': {
                'ids': [],
                'directory': 'AmsterdamUMCdb-v1.0.2',
                'columns': ['admissionid', 'itemid', 'start', 'stop', 'duration']
            }
        }
    }

    # Define concepts in low-memory tables which are later just copied
    concepts_to_skip = ['adm', 'age', 'sex', 'death', 'death_1year', 'los_hosp', 'los_icu']

    # Add relevant information to table_id_map
    for source in ['miiv', 'aumc']:
        for concept in concept_dict.keys():
            if 'concepts' in concept_dict[concept].keys() or concept in concepts_to_skip:
                continue
            if source not in concept_dict[concept]['sources'].keys():
                print(f'Concept {concept} not available for source {source}')
                continue
            if source == 'aumc' and (concept == 'height' or concept == 'weight'):
                continue
            for index, dict_ in enumerate(concept_dict[concept]['sources'][source]):
                if concept == 'samp' and source == 'miiv':
                    continue
                try:
                    table = dict_['table']
                    if table == 'emar_merged':
                        continue
                    table_id_map[source][table]['ids'].extend(dict_['ids'])
                except:
                    table_id_map[source][table]['ids'].extend([dict_['ids']])

    # Store subsets of raw files in 'reduced' directory
    for source in ['miiv', 'aumc']:
        for table in table_id_map[source].keys():
            if DATA_PATH / source / 'reduced' / (table + '.parquet') not in required:
                continue
            print(source, table, flush=True)
            if source == 'miiv':
                encoding = 'utf-8'
            else:
                encoding = 'latin-1'
            subdirectory = table_id_map[source][table]['directory']
            columns = table_id_map[source][table]['columns']
            # Keep mixed numeric/text fields consistent across CSV chunks.
            text = {'chartevents': 'value', 'listitems': 'value', 'prescriptions': 'dose_val_rx'}
            dtype = {text[table]: str} if table in text else None
            df_iter = pd.read_csv(f'{path_raw_data}{source}/{subdirectory}/{table}.csv', encoding=encoding,
                                  usecols=columns, dtype=dtype, low_memory=False, chunksize=1_000_000, iterator=True)
            df_read = []
            for df in df_iter:
                relevant_ids = table_id_map[source][table]['ids']
                if table == 'prescriptions':
                    relevant_ids = [i.lower() for i in relevant_ids]
                    unique_drugs = df['drug'].dropna().unique()
                    relevant_ids = [j for i in relevant_ids for j in unique_drugs if i in j.lower()]
                    df = df[df['drug'].isin(relevant_ids)].copy()
                else:
                    df = df[df['itemid'].isin(relevant_ids)].copy()
                if table == 'chartevents':
                    df.loc[df['value'] == 'No Response-ETT', 'valuenum'] = 0
                df_read.append(df)
            df = pd.concat(df_read)
            df.to_parquet(f'{path_raw_data}{source}/reduced/{table}.parquet', index=False)
            del df, df_read

    # Copy low memory files to 'reduced' directory as parquet files
    pd.read_csv(path_raw_data+'miiv/hosp/patients.csv').to_parquet(path_raw_data+'miiv/reduced/patients.parquet',
                                                                   index=False)
    pd.read_csv(path_raw_data+'miiv/hosp/admissions.csv').to_parquet(path_raw_data+
                                                                     'miiv/reduced/admissions.parquet',
                                                                     index=False)
    pd.read_csv(path_raw_data + 'miiv/hosp/services.csv').to_parquet(path_raw_data+'miiv/reduced/services.parquet',
                                                                     index=False)
    pd.read_csv(path_raw_data+'miiv/icu/icustays.csv').to_parquet(path_raw_data+'miiv/reduced/icustays.parquet',
                                                                  index=False)
    pd.read_csv(path_raw_data+'aumc/AmsterdamUMCdb-v1.0.2/admissions.csv', encoding='latin-1').to_parquet(path_raw_data+
                                                                                  'aumc/reduced/admissions.parquet',
                                                                                  index=False)

    # Calculate intime and outtime as defined by first and last measurement of heart rate for miiv and aumc
    num = pd.read_parquet(path_raw_data+'aumc/reduced/numericitems.parquet')
    hr_id_aumc = concept_dict['hr']['sources']['aumc'][0]['ids']
    hr_aumc = num[num['itemid'] == hr_id_aumc].copy()
    hr_aumc = hr_aumc[hr_aumc['value'] > 0]
    hr_aumc = hr_aumc.rename({'admissionid': 'stay_id'}, axis=1)
    del num
    admissions = pd.read_parquet(path_raw_data+'aumc/reduced/admissions.parquet')
    adm_info_aumc = admissions[['admissionid', 'admittedat', 'dischargedat']].copy()
    adm_info_aumc = adm_info_aumc.rename({'admissionid': 'stay_id', 'admittedat': 'adm_time',
                                          'dischargedat': 'dis_time'}, axis=1)
    adm_info_aumc = adm_info_aumc.set_index('stay_id')
    adm_info_aumc = adm_info_aumc.join(hr_aumc.groupby('stay_id')['measuredat'].min()) \
                                                                               .rename({'measuredat': 'intime'},
                                                                                        axis=1)
    adm_info_aumc = adm_info_aumc.join(hr_aumc.groupby('stay_id')['measuredat'].max()) \
                                                                               .rename({'measuredat': 'outtime'},
                                                                                        axis=1)
    adm_info_aumc['los'] = ms_to_h(adm_info_aumc['outtime'] - adm_info_aumc['intime'])
    adm_info_aumc['los_adm'] = ms_to_h(adm_info_aumc['dis_time'] - adm_info_aumc['adm_time'])
    adm_info_aumc_final = adm_info_aumc[~adm_info_aumc['los'].isna()].reset_index()
    print(f'For aumc {len(adm_info_aumc) - len(adm_info_aumc_final)} were dropped due to'
          ' missing heart rate measurements.')
    adm_info_aumc_final.to_parquet(path_raw_data+'aumc/reduced/adm_info.parquet')

    chart = pd.read_parquet(path_raw_data+'miiv/reduced/chartevents.parquet')
    icustays = pd.read_parquet(path_raw_data+'miiv/reduced/icustays.parquet')
    hr_id_miiv = concept_dict['hr']['sources']['miiv'][0]['ids']
    hr_miiv = chart[chart['itemid'] == hr_id_miiv].copy()
    hr_miiv = hr_miiv[hr_miiv['valuenum'] > 0]
    del chart

    adm_info_miiv = icustays[['subject_id', 'stay_id', 'hadm_id', 'intime', 'outtime']].copy()
    adm_info_miiv = adm_info_miiv.rename({'intime': 'adm_time', 'outtime': 'dis_time'}, axis=1)
    adm_info_miiv = adm_info_miiv.set_index('stay_id')
    adm_info_miiv = adm_info_miiv.join(hr_miiv.groupby('stay_id')['charttime'].min()) \
                                                                              .rename({'charttime': 'intime'},
                                                                                       axis=1)
    adm_info_miiv = adm_info_miiv.join(hr_miiv.groupby('stay_id')['charttime'].max()) \
                                                                              .rename({'charttime': 'outtime'},
                                                                                       axis=1)
    adm_info_miiv['los'] = s_to_h((pd.to_datetime(adm_info_miiv['outtime'])
                                  - pd.to_datetime(adm_info_miiv['intime'])).dt.total_seconds())
    adm_info_miiv['los_adm'] = s_to_h((pd.to_datetime(adm_info_miiv['dis_time'])
                                   - pd.to_datetime(adm_info_miiv['adm_time'])).dt.total_seconds())
    adm_info_miiv_final = adm_info_miiv[~adm_info_miiv['los'].isna()].reset_index()
    print(f'For miiv {len(adm_info_miiv) - len(adm_info_miiv_final)} were dropped due to'
          ' missing heart rate measurements.')
    adm_info_miiv_final.to_parquet(path_raw_data+'miiv/reduced/adm_info.parquet')

    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Reduced tables missing after conversion: {missing}")
    print(f"Built {len(required)} required reduced tables.")
