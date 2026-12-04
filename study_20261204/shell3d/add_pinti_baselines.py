"""Append full published transductive graph comparisons before model locking.

Run once AFTER the two kernel-complexity searches have been merged. The
published preset and 16-setting tuned posterior are separate comparators for
each of the three anchor levels. They use the common 256 training labels and all 64 unlabeled
selection anchors. The selector uses selection labels only to rank grid results.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import argparse,json,csv,time
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import joblib
import select_2d_models as selection
from pinti_transductive import PintiComplianceCorrection,development_grid
from merge_q8_records import verify_merged,digest
from q8_study_protocol import verify as verify_study_protocol

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--workers',type=int,default=4);a=p.parse_args();root=a.root
    if not 1<=a.workers<=4:raise ValueError('At most four ML workers')
    if (root/'locked_model_selection.json').exists():raise RuntimeError('Correction is already locked')
    verify_merged(root,'development');out=root/'development_models';report=json.loads((out/'selection_summary.json').read_text())
    if report['acquisition_protocol']!=verify_study_protocol(root):raise RuntimeError('Pinti acquisition protocol differs from full selector')
    if report.get('pinti_full_posterior_added'):raise RuntimeError('Pinti comparison already exists')
    if digest(root/'development'/'records.json')!=report['data_sha256']:raise RuntimeError('Development data changed')
    ids,sp,x,m=selection.load_records(root/'development'/'records.json');fit=np.flatnonzero(sp=='fit');val=np.flatnonzero(sp=='selection')
    if len(fit)!=256 or len(val)!=64:raise RuntimeError('Unexpected development split')
    models=joblib.load(out/'development_best_models.joblib')
    with np.load(out/'development_selection_predictions.npz') as ar:pred={k:ar[k] for k in ar.files}
    target=m[selection.REFERENCE_LEVEL];rows=[];fixed=[];best={};start=time.perf_counter()
    def run(pair,config,preset=False):
        t=time.perf_counter();lo,hi=selection.PAIRS[pair][:2]
        model=PintiComplianceCorrection(**config).fit(None,m[hi][fit],target[fit],None)
        row=dict(pair=pair,family='pinti_published' if preset else 'pinti_tuned',centers=None,
                 gamma_multiplier=None,**config,required_FE_level=hi,query_graph='256 labeled + 64 unlabeled selection anchors',
                 eligible_primary=False,batch_dependent=True)
        try:
            pp=model.predict(None,m[hi][val],None);e,invalid=selection.errors(pp,target[val])
            row.update(selection.summary(e,invalid));row['graph_metadata']=model.last_prediction_metadata_
        except Exception as ex:
            pp=np.full_like(target[val],np.nan);e,invalid=selection.errors(pp,target[val])
            row.update(selection.summary(e,invalid));row['error']=repr(ex)
        row['elapsed_s']=time.perf_counter()-t
        return row,model,pp
    for pair in selection.PAIRS:
        row,model,pp=run(pair,{},True);key=pair+'__pinti_published'
        fixed.append(dict(name=key,**row));models[key]=model;pred[key]=pp
        print('PINTI_PUBLISHED',key,json.dumps(row),flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(run,pair,cfg) for pair in selection.PAIRS for cfg in development_grid()]
        for f in as_completed(futures):
            row,model,pp=f.result();rows.append(row);key=row['pair']+'__pinti_tuned'
            if 'error' not in row:
                rank=(row['invalid']>0,row['invalid'],row['score'])
                old=best.get(key)
                if old is None or rank<(old[0]['invalid']>0,old[0]['invalid'],old[0]['score']):best[key]=(row,model,pp)
    for key,(row,model,pp) in best.items():
        report['best_by_family'][key]=row;models[key]=model;pred[key]=pp
        print('PINTI_TUNED',key,json.dumps(row),flush=True)
    selection.write_csv(out/'pinti_full_grid.csv',rows)
    # Existing learned families and their 256-fit model objects remain unchanged.
    report['fixed']+=fixed;report['grid_trials']+=len(rows);report['elapsed_seconds']+=time.perf_counter()-start
    report['pinti_full_posterior_added']=True
    report['pinti_protocol']=dict(published_equations=[1,3,4,5,18,19,20,21],automatic_preset=dict(beta=2,neighbors=7,sd_ratio=3,bandwidth_scale=1),
        grid=development_grid(),label_acquisition='same prescribed IDs as all competitors, not original spectral active acquisition',
        query_batch='All 64 selection LF anchors; all query anchors of each final evaluation stage',
        output='raw additive packed compliance; indefinite predictions are retained',
        cost='one anchor FE per query plus full graph/posterior computation per batch',
        risk='No inherited IID per-case risk certificate for this transductive comparator',
        failed_grid_configs=sum('error' in r for r in rows))
    report['paired_gains_over_global'].update({key:dict(**selection.paired_gain(
        selection.errors(pred[key.split('__')[0]+'__global_scalar'],target[val])[0],selection.errors(pred[key],target[val])[0]),
        interval_scope='descriptive on this fixed transductive batch; not independent-query inference') for key in best})
    old_search=list(csv.DictReader((out/'selection_search.csv').open(newline='')))
    selection.write_csv(out/'selection_search.csv',old_search+rows)
    selection.write_csv(out/'fixed_comparators.csv',report['fixed'])
    errors=[]
    for key,pp in pred.items():
        if key in ['ids','geometry','reference']:continue
        ee,_=selection.errors(pp,target[val]);errors.extend(dict(id=str(i),model=key,error=float(e)) for i,e in zip(ids[val],ee))
    selection.write_csv(out/'selection_geometry_errors.csv',errors)
    joblib.dump(models,out/'development_best_models.joblib');np.savez_compressed(out/'development_selection_predictions.npz',**pred)
    (out/'selection_summary.json').write_text(json.dumps(report,indent=2))
    print('PINTI_COMPARISONS_APPENDED',len(rows),len(best),flush=True)

if __name__=='__main__':main()
