"""Audit raw, held-out treatment probabilities for each survival seed and fixed fold."""
import argparse
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

import survival_rt_analysis as rt
from paper_seed_fits import FixedFoldSurvival, SEEDS, SURVIVAL_INPUT, cache_folder, fit_survival


def propensity_predictions(data,seed):
    config=FixedFoldSurvival(seed=seed)
    result={}
    outer=rt._folds(data,config,seed+200,[],"aumc_r_outer")
    for number,(train,test) in enumerate(outer,1):
        tr,te=rt._subset(data,train),rt._subset(data,test)
        base=seed+100000+10000*number
        inner=rt._folds(tr,config,base+20,[],"inner")
        for index,(fit,heldout) in enumerate(inner,1):
            model=rt._propensity(rt._subset(tr,fit),config,base+1000*index+200)
            result[f"outer{number}_inner{index}"]=model.predict_proba(tr["x"][heldout])[:,list(model.classes_).index(1)]
        model=rt._propensity(tr,config,base+500)
        result[f"outer{number}_evaluation"]=model.predict_proba(te["x"])[:,list(model.classes_).index(1)]
    return result


def overlap_table(seed_predictions):
    rows=[]
    limit=FixedFoldSurvival().min_propensity
    avg={k:np.mean([values[k] for values in seed_predictions.values()],axis=0)
         for k in seed_predictions[1]}
    for seed,stages in [*seed_predictions.items(),("ensemble",avg)]:
        for stage,p in stages.items():
            if not np.all(np.isfinite(p) & (p>0) & (p<1)):
                raise ValueError("Undefined uncapped treatment weight")
            rows.append(dict(seed=seed,stage=stage,n=len(p),minimum=p.min(),maximum=p.max(),
                             below=int((p<limit).sum()),above=int((p>1-limit).sum())))
    return pd.DataFrame(rows)


def audit_folder():
    return cache_folder("survival")/"overlap"


def prediction_path(seed, table):
    scores=table.loc[table.seed.astype(str)==str(seed)]
    if len(scores)!=12:
        raise ValueError("Incomplete audit of three outer and nine inner predictions")
    strict=cache_folder("survival")
    directory=strict/"support_sensitivity" if (scores.below+scores.above).any() else strict
    return directory/f"seed_{seed:02d}.npz"


def prepare(seeds=SEEDS):
    """Keep strict fits separate from raw-probability sensitivity fits on identical folds."""
    from main_cohort_survival import validate_inputs
    validate_inputs()
    folder=audit_folder()
    folder.mkdir(parents=True,exist_ok=True)
    data=[rt._read_cohort(SURVIVAL_INPUT/f"df_{s}_survival.csv",FixedFoldSurvival(),restrict_baseline_hr=False)
          for s in ("miiv","aumc")]
    for seed in seeds:
        values=propensity_predictions(data[1],seed)
        stage_rows=overlap_table({1:values}).query("seed==1").assign(seed=seed)
        path=prediction_path(seed,stage_rows)
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            config=FixedFoldSurvival(seed=seed)
            if (stage_rows.above+stage_rows.below).any():
                # The strict analysis is unavailable for this seed. Preserve the raw
                # propensity estimates from the same forests in a separate sensitivity fit.
                config=replace(config,min_propensity=0.)
            arrays=fit_survival(config,data)
            with TemporaryDirectory(dir=path.parent) as temp:
                staged=Path(temp)/path.name
                np.savez_compressed(staged,**arrays)
                staged.replace(path)
        with np.load(path,allow_pickle=False) as fitted:
            for number,(_,idx) in enumerate(rt._folds(data[1],FixedFoldSurvival(seed=seed),seed+200,[],"outer"),1):
                np.testing.assert_allclose(fitted["propensity"][idx],values[f"outer{number}_evaluation"],rtol=0,atol=1e-12)
        np.savez_compressed(folder/f"seed_{seed:02d}.npz",**values)
        print(f"Verified survival seed {seed}: {int((stage_rows.below+stage_rows.above).sum())} support exceptions",flush=True)


def audited_inputs():
    folder=audit_folder()
    values={}
    for seed in SEEDS:
        with np.load(folder/f"seed_{seed:02d}.npz",allow_pickle=False) as p:
            values[seed]={k:p[k] for k in p.files}
    table=overlap_table(values)
    paths={seed:prediction_path(seed,table) for seed in SEEDS}
    return paths,table


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    prepare(parser.parse_args().seeds)
