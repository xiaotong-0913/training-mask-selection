"""Reproduce primary checkpoint choices and Table 4 from supplied study records.
This entry point does not train models or reconstruct test predictions.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.stats import t
from selection import select_epoch

RULES={'Clean-NLL':('val_nll_0.00',False),
       'Joint-NLL':('ES-Joint_nll',False),
       'Clean-F1':('val_clean_f1',True),
       'Joint-F1':('val_joint_f1',True)}

def paired_summary(values):
    x=np.asarray(values,float)
    n=len(x);mean=x.mean();sd=x.std(ddof=1)
    half=t.ppf(.975,n-1)*sd/np.sqrt(n)
    return {'n':n,'mean':mean,'sd':sd,'ci_low':mean-half,'ci_high':mean+half}

def main():
    here=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=here/'reproduced')
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    # Freeze the replayed choices from validation curves before opening test-score records.
    curves=pd.read_csv(here/'data/validation_curves.csv.gz')
    choices=[]
    for (ds,seed,q),c in curves.groupby(['dataset','seed','q']):
        c=c.sort_values('epoch')
        assert c.epoch.tolist()==list(range(1,101))
        for mode in ['offline100','online10']:
            for rule,(column,maximize) in RULES.items():
                epoch,stop,trigger=select_epoch(c,column,maximize,mode,patience=10,delta=1e-6)
                choices.append(dict(dataset=ds,seed=seed,q=q,mode=mode,rule=rule,
                    selected_epoch=epoch,stop_epoch=stop,patience_triggered=trigger))
    choices=pd.DataFrame(choices)
    choices.to_csv(args.output/'checkpoint_choices.csv',index=False)
    records=pd.read_csv(here/'data/primary_results.csv.gz')
    keys=['dataset','seed','q','mode','rule']
    joined=choices.merge(records,on=keys,suffixes=('_replayed','_recorded'),validate='one_to_one')
    assert len(joined)==len(choices)==len(records)==720
    for name in ['selected_epoch','stop_epoch','patience_triggered']:
        assert (joined[name+'_replayed']==joined[name+'_recorded']).all(),name
    effects=[]
    for (ds,seed,mode),block in records.groupby(['dataset','seed','mode']):
        b=block.set_index(['q','rule'])
        for q in [.2,.8]:
            gn=100*(b.loc[(q,'Joint-NLL'),'test_joint_f1']-b.loc[(1.,'Joint-NLL'),'test_joint_f1'])
            gf=100*(b.loc[(q,'Joint-F1'),'test_joint_f1']-b.loc[(1.,'Joint-F1'),'test_joint_f1'])
            dr=100*(b.loc[(q,'Joint-F1'),'test_missing_f1']-b.loc[(1.,'Joint-F1'),'test_missing_f1'])
            effects.append(dict(dataset=ds,seed=seed,mode=mode,q=q,G_NLL=gn,G_F1=gf,I=gf-gn,delta_missing=dr))
    effects=pd.DataFrame(effects);assert len(effects)==120
    effects.to_csv(args.output/'paired_effects.csv',index=False)
    rows=[]
    for (ds,q),b in effects[effects['mode']=='offline100'].groupby(['dataset','q']):
        assert len(b)==10
        for metric in ['G_NLL','G_F1','I','delta_missing']:
            rows.append(dict(dataset=ds,q=q,metric=metric,**paired_summary(b[metric])))
    table=pd.DataFrame(rows);table.to_csv(args.output/'table4.csv',index=False)
    expected={('bank',.2):-.712,('bank',.8):-.449,
              ('wine_red',.2):.019,('wine_red',.8):.681,
              ('covertype20k',.2):-10.758,('covertype20k',.8):-10.879}
    interactions=table[table.metric=='I'].set_index(['dataset','q'])
    for key,value in expected.items():assert abs(interactions.loc[key,'mean']-value)<.00051
    report={'replayed_choices':720,'matching_recorded_choices':720,
            'primary_seed_level_interaction_records':120,'fullbudget_interaction_records':60,
            'table4_groups':6,'seeds_per_group':10,
            'interval':'pointwise paired-seed t interval, df=9',
            'test_probabilities_recomputed':False,'new_training_runs':0}
    (args.output/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    print(interactions[['mean','ci_low','ci_high']].to_string(float_format=lambda x:f'{x:.3f}'))

if __name__=='__main__':main()
