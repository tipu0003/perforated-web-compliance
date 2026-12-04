"""Figures and tables from accepted, immutable shell confirmation outputs only.

No FE execution, model loading, fitting, tuning, input rewriting or label-based
model selection. Canonical Frobenius errors are derived analysis, not a frozen
selection metric. All finite indefinite predictions remain visible.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PRIMARY='quadratic_coarse_mid__gram_equivariant'
PACKED='quadratic_coarse_mid__packed_full_log_krr'
Q8MID='quadratic_mid_FEM'
GLOBAL='quadratic_coarse_mid__global_scalar'
SPECTRAL='quadratic_coarse_mid__equivariant_quadratic'
PINTI='quadratic_coarse_mid__pinti_published'
PINTI_TUNED='quadratic_coarse_mid__pinti_tuned'
ADDITIVE='quadratic_coarse_mid__additive_full_krr'
SPLITS=('test_ID','test_OOD')
SPLIT_NAMES={'test_ID':'Within-range IID','test_OOD':'Shifted geometry'}
BLOCKS=('observed_block_energy_error','complement_block_energy_error','cross_block_scaled_error')
BLOCK_LABELS=('PP energy error','QQ energy error','Scaled cross-block error')
FOCUS=(PRIMARY,Q8MID,PACKED,GLOBAL,SPECTRAL,PINTI,PINTI_TUNED,ADDITIVE)
COLORS={PRIMARY:'#0072B2',PACKED:'#D55E00',GLOBAL:'#009E73',Q8MID:'#222222',SPECTRAL:'#56B4E9',PINTI:'#7B61A8',PINTI_TUNED:'#CC79A7',ADDITIVE:'#E69F00'}
PALETTE=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#7B61A8','#222222','#8A6A28','#53917E']
SHORT={PRIMARY:'Q8 Gram',PACKED:'Q8 full packed log',GLOBAL:'Q8 global scalar',Q8MID:'Q8 middle FE',SPECTRAL:'Q8 spectral',PINTI:'Pinti published',PINTI_TUNED:'Pinti tuned',ADDITIVE:'Q8 full additive'}
WIDTH=180/25.4

def require(ok,message):
    if not ok:raise ValueError(message)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def close(a,b):return np.allclose(a,b,rtol=3e-8,atol=3e-12,equal_nan=True)
def sanitize(value):
    if isinstance(value,dict):return {str(k):sanitize(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [sanitize(v) for v in value]
    if isinstance(value,np.ndarray):return sanitize(value.tolist())
    if isinstance(value,np.generic):return sanitize(value.item())
    if isinstance(value,float) and not np.isfinite(value):return str(value)
    return value

def label(key):
    if key in SHORT:return SHORT[key]
    names={'coarse_mid':'P1 C/M','mid_fine':'P1 M/F','quadratic_coarse_mid':'Q8 C/M','three_mesh':'P1 three mesh','geometry':'Geometry',
      'gram_equivariant':'Gram','packed_full_log_krr':'full packed log','packed_log_krr':'packed log','global_scalar':'global scalar',
      'global_spectral':'global spectral','global_tensor':'global tensor','equivariant_quadratic':'spectral','additive_full_krr':'full additive',
      'additive_krr':'additive','graph_mf':'inductive graph','learned_scalar':'learned scalar','pinti_published':'Pinti published',
      'pinti_tuned':'Pinti tuned','three_mesh_equivariant':'tensor','geometry_only_spd':'geometry-only SPD',
      'response':'Response','projected':'Projected','random_three':'random loads','vertical_three':'vertical loads','gram':'Gram','coordinate':'coordinate'}
    return ': '.join(names.get(x,x.replace('_',' ')) for x in key.split('__'))

def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':9,'axes.titlesize':9,
      'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7.5,'axes.linewidth':.65,'lines.linewidth':1.5,
      'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white',
      'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'mathtext.fontset':'dejavusans'})
def clean(ax):
    ax.grid(color='#d9dfe4',lw=.45,alpha=.7);ax.tick_params(direction='out',length=3,width=.6)
def save(fig,out,name):
    for ext in ('pdf','svg','png'):fig.savefig(out/(name+'.'+ext),dpi=600)
    plt.close(fig)

def errors(pred,ref):
    pred=np.asarray(pred,float);ref=np.asarray(ref,float)
    require(pred.shape==ref.shape and ref.ndim==3,'Prediction/reference dimensions differ')
    require(np.isfinite(ref).all(),'Reference is nonfinite');L=np.linalg.cholesky((ref+ref.swapaxes(-1,-2))/2)
    finite=np.isfinite(pred).all(axis=(1,2));energy=np.full(len(ref),np.inf);frob=energy.copy();positive=np.zeros(len(ref),bool)
    if finite.any():
        p=(pred[finite]+pred[finite].swapaxes(-1,-2))/2;d=p-ref[finite]
        w=np.linalg.solve(L[finite],d);w=np.linalg.solve(L[finite],w.swapaxes(-1,-2)).swapaxes(-1,-2)
        energy[finite]=np.max(abs(np.linalg.eigvalsh((w+w.swapaxes(-1,-2))/2)),axis=1)
        frob[finite]=np.linalg.norm(d,axis=(1,2))/np.linalg.norm(ref[finite],axis=(1,2))
        positive[finite]=np.linalg.eigvalsh(p)[:,0]>0
    return dict(energy=energy,frobenius=frob,finite=finite,positive=positive)

def projection(ids,strategy,response):
    answer=[]
    for gid in ids:
        if strategy=='vertical_three':p=np.eye(6)[:,:3]
        else:
            require(strategy=='random_three','Unknown frozen load strategy')
            key='common_random_subspace' if response else str(gid)
            h=hashlib.sha256(('412061|'+key).encode()).digest();rng=np.random.default_rng(int.from_bytes(h[:8],'little'))
            q,r=np.linalg.qr(rng.normal(size=(6,3)),mode='reduced');p=q*np.where(np.diag(r)>=0,1.,-1.)[None,:]
        answer.append(p)
    return np.asarray(answer)

def block_errors(pred,ref,p):
    finite=np.isfinite(pred).all(axis=(1,2));values={k:np.full(len(ref),np.nan) for k in BLOCKS}
    if not finite.any():return values
    pred,ref,p=pred[finite],ref[finite],p[finite]
    require(close(p.swapaxes(-1,-2)@p,np.eye(3)),'Projection is not orthonormal')
    q=np.asarray([np.linalg.qr(pi,mode='complete')[0][:,3:] for pi in p]);pt=p.swapaxes(-1,-2);qt=q.swapaxes(-1,-2)
    a=pt@ref@p;b=qt@ref@q
    values[BLOCKS[0]][finite]=errors(pt@pred@p,a)['energy'];values[BLOCKS[1]][finite]=errors(qt@pred@q,b)['energy']
    cross=pt@(pred-ref)@q;v=np.linalg.solve(np.linalg.cholesky(a),cross)
    v=np.linalg.solve(np.linalg.cholesky(b),v.swapaxes(-1,-2)).swapaxes(-1,-2)
    values[BLOCKS[2]][finite]=np.linalg.svd(v,compute_uv=False)[:,0]
    return values

def observed_objective(pred,ref,anchor,p,response):
    finite=np.isfinite(pred).all(axis=(1,2));result=np.full(len(ref),np.inf)
    if not finite.any():return result
    if response:
        L=np.linalg.cholesky(anchor[finite]);actual=np.linalg.solve(L,ref[finite]@p[finite]);d=np.linalg.solve(L,(pred[finite]-ref[finite])@p[finite])
        result[finite]=np.linalg.norm(d,axis=(1,2))/np.linalg.norm(actual,axis=(1,2))
    else:result[finite]=errors(p[finite].swapaxes(-1,-2)@pred[finite]@p[finite],p[finite].swapaxes(-1,-2)@ref[finite]@p[finite])['energy']
    return result

def summary(values):
    with np.errstate(invalid='ignore'):return dict(median=float(np.median(values)),p90=float(np.quantile(values,.9)),maximum=float(np.max(values)))

def load_inputs(manifest):
    manifest=Path(manifest).resolve();obj=read(manifest);require(obj['schema']=='final-shell-figure-input-v1','Unknown input manifest')
    paths={name:(manifest.parent/item['path']).resolve() for name,item in obj['files'].items()}
    for name,p in paths.items():require(sha(p)==obj['files'][name]['sha256'],'Input hash changed: '+name)
    # Revalidate acceptance and cross-file bindings even if the outer manifest was copied.
    from prepare_shell_figure_inputs import verify
    rebound=verify(paths['full_lock'].parent,paths['full_review'])
    require({k:Path(v['path']).resolve() for k,v in rebound['files'].items()}==paths,'Manifest role mapping differs from accepted source layout')
    full=np.load(paths['full_predictions'],allow_pickle=False);partial=np.load(paths['partial_predictions'],allow_pickle=False)
    ids=full['ids'].astype(str);splits=full['splits'].astype(str);ref=full['reference'];fullkeys=set(full.files)-{'ids','splits','geometry','reference'}
    pkeys=set(partial.files)-{'ids','splits','reference'};lock=read(paths['partial_lock']);selection=read(paths['selection_summary'])
    require(len(ids)==192 and len(set(ids))==192 and Counter(splits)=={'test_ID':128,'test_OOD':64},'Final population is incomplete')
    require(ref.shape==(192,6,6) and np.isfinite(ref).all(),'Invalid six-port reference');np.linalg.cholesky(ref)
    expected=set(selection['best_by_family'])|{r['name'] for r in selection['fixed']}
    require(fullkeys==expected and len(fullkeys)==54,'The full 54-method comparison changed')
    require(pkeys==set(lock['routes']) and len(pkeys)==52,'The partial 52-route comparison changed')
    require(np.array_equal(ids,partial['ids'].astype(str)) and np.array_equal(splits,partial['splits'].astype(str)) and np.array_equal(ref,partial['reference']),'Partial confirmation identities/reference differ')
    audit_records=read(paths['audit_records']);expected_audit={str(g) for g in ids if int(str(g).rsplit('_',1)[-1])%8==0}
    require(len(audit_records)==24 and {r['id'] for r in audit_records}==expected_audit,'The fixed 24-case audit changed')
    require(Counter(r['split'] for r in audit_records)=={'test_ID':16,'test_OOD':8},'Audit split counts differ')
    coordinate=read(paths['full_report'])['actual_operator_basis_change'];full_lock=read(paths['full_lock'])
    require(set(coordinate)==set(full_lock['all_model_keys']) and len(coordinate)==39,'Coordinate report omits frozen model routes')
    for name,item in coordinate.items():
        if 'excluded' not in item and 'error' not in item:require(item['basis_condition']==4.,'Coordinate transformation condition changed')
    return dict(manifest=obj,paths=paths,ids=ids,splits=splits,reference=ref,
      full={k:full[k] for k in sorted(fullkeys)},partial={k:partial[k] for k in sorted(pkeys)},
      routes=lock['routes'],audit_records=audit_records,full_report=read(paths['full_report']))

def analyze(data):
    ids,sp,ref=data['ids'],data['splits'],data['reference'];tables=[];geometry=[];metrics={};blocks={};contrasts=[]
    saved_full=pd.read_csv(data['paths']['full_metrics']).set_index(['model','split'])
    saved_fg=pd.read_csv(data['paths']['full_geometry']).set_index(['model','id'])
    saved_pg=pd.read_csv(data['paths']['partial_geometry']).set_index(['name','id'])
    saved_bg=pd.read_csv(data['paths']['block_errors']).set_index(['name','id'])
    def exact_rows(frame,expected,name):
        require(frame.index.is_unique and len(frame)==len(expected) and set(frame.index)==expected,'Missing, extra or duplicate '+name+' rows')
    exact_rows(saved_full,{(k,s) for k in data['full'] for s in SPLITS},'full summary')
    exact_rows(saved_fg,{(k,g) for k in data['full'] for g in ids},'full geometry')
    exact_rows(saved_pg,{(k,g) for k in data['partial'] for g in ids},'partial geometry')
    exact_rows(saved_bg,{(k,g) for k in data['partial'] for g in ids},'partial block')
    for frame,keys in [(saved_fg,data['full']),(saved_pg,data['partial']),(saved_bg,data['partial'])]:
        for k in keys:require(np.array_equal(frame.loc[k].reindex(ids)['split'].to_numpy(),sp),'CSV population labels differ: '+k)
    for study in ('full','partial'):
        for key,pred in data[study].items():
            e=errors(pred,ref);metrics[study,key]=e
            if study=='partial':
                route=data['routes'][key];p=projection(ids,route['strategy'],route['study']=='response')
                blocks[key]=block_errors(pred,ref,p);anchor={'coarse_mid':'mid_FEM','mid_fine':'fine_FEM','quadratic_coarse_mid':Q8MID,'three_mesh':'fine_FEM'}[route['pair']]
                e['observed_objective']=observed_objective(pred,ref,data['full'][anchor],p,route['study']=='response')
                saved=saved_pg.loc[key].reindex(ids)
                require(close(e['energy'],saved.energy_error),'Partial energy mismatch: '+key)
                require(close(e['observed_objective'],saved.observed_error),'Partial observed objective mismatch: '+key)
                require(np.array_equal(e['finite'],saved_bg.loc[key].reindex(ids).prediction_finite.to_numpy()),'Partial finite flags differ: '+key)
                for b,v in blocks[key].items():require(close(v,saved_bg.loc[key].reindex(ids)[b]),'Partial block mismatch: '+key+' '+b)
            else:require(close(e['energy'],saved_fg.loc[key].reindex(ids).error),'Full geometry error mismatch: '+key)
            for split in SPLITS:
                keep=sp==split;s=summary(e['energy'][keep]);finite=e['finite'][keep];positive=e['positive'][keep]
                row=dict(study=study,model=key,label=label(key),split=split,n=int(keep.sum()),finite_count=int(finite.sum()),nonfinite_count=int((~finite).sum()),
                  finite_nonSPD_count=int((finite&~positive).sum()),invalid_count=int((~positive).sum()),**{k+'_percent':100*v for k,v in s.items()},
                  median_frobenius_percent=100*float(np.median(e['frobenius'][keep])))
                if study=='full':
                    old=saved_full.loc[(key,split)]
                    require(all(close(s[k],old[k]) for k in s) and int(old.n)==row['n'] and int(old.invalid)==row['invalid_count'],'Full summary mismatch: '+key+' '+split)
                else:
                    row.update(protocol=route['study'],strategy=route['strategy'],pair=route['pair'],family=route['family'],
                      observed_objective_median_percent=100*float(np.median(e['observed_objective'][keep])))
                    for b,v in blocks[key].items():
                        finite_values=v[keep&np.isfinite(v)]
                        for k,val in (summary(finite_values).items() if len(finite_values) else ((k,np.nan) for k in ('median','p90','maximum'))):row[b+'_'+k+'_percent']=100*val
                tables.append(row)
            for i,gid in enumerate(ids):geometry.append(dict(study=study,model=key,id=gid,split=sp[i],energy_error_percent=100*e['energy'][i],frobenius_error_percent=100*e['frobenius'][i],finite=bool(e['finite'][i]),positive_definite=bool(e['positive'][i])))
    for key in data['full']:
        if key==PRIMARY:continue
        for split in SPLITS:
            keep=(sp==split);a=metrics['full',key]['energy'];b=metrics['full',PRIMARY]['energy'];finite=keep&np.isfinite(a)&np.isfinite(b);d=a[finite]-b[finite]
            if len(d):
                rng=np.random.default_rng(993);boot=np.median(d[rng.integers(0,len(d),(5000,len(d)))],axis=1)
                med,lo,hi=float(np.median(d)),float(np.quantile(boot,.025)),float(np.quantile(boot,.975))
            else:med=lo=hi=np.nan
            contrasts.append(dict(comparator=key,label=label(key),split=split,n=int(keep.sum()),finite_pairs=len(d),excluded_nonfinite_pairs=int(keep.sum())-len(d),
              median_gain_pp=100*med,ci95_low_pp=100*lo,ci95_high_pp=100*hi,primary_better_count=int((d>0).sum()),comparator_better_count=int((d<0).sum()),ties=int((d==0).sum()),bootstrap_seed=993,bootstrap_draws=5000,simultaneous_interval=False))
    table=pd.DataFrame(tables);contrast=pd.DataFrame(contrasts);audit_rows=[];mesh=[];idx={g:i for i,g in enumerate(ids)}
    saved_a=pd.read_csv(data['paths']['audit_errors']).set_index(['study','name','id'])
    expected_audit_rows={(('test_evaluation' if study=='full' else 'partial_test_evaluation'),k,r['id']) for study in ('full','partial') for k in data[study] for r in data['audit_records']}
    exact_rows(saved_a,expected_audit_rows,'reference audit')
    for r in sorted(data['audit_records'],key=lambda r:r['id']):
        i=idx[r['id']];u=np.asarray(r['C'],float)[None];target=ref[i:i+1];delta=errors(target,u)['energy'][0]
        require(r['level']=='quadratic_audit_reference' and r['element']=='SHELL281','Wrong audit formulation/level')
        mesh.append(dict(id=r['id'],split=r['split'],q8_fine_to_extra_percent=100*delta))
        for study in ('full','partial'):
            for key,pred in data[study].items():
                base=metrics[study,key]['energy'][i];actual=errors(pred[i:i+1],u)['energy'][0];bound=delta+(1+delta)*base
                source_study='test_evaluation' if study=='full' else 'partial_test_evaluation';old=saved_a.loc[(source_study,key,r['id'])]
                require(bool(old.prediction_finite)==bool(np.isfinite(pred[i]).all()),'Audit finite flag differs: '+key)
                require(old.split==r['split']==sp[i],'Audit split labels differ: '+key)
                if np.isfinite(pred[i]).all():
                    require(close([base,actual,delta,bound],[old.error_to_q8_fine,old.error_to_q8_extra,old.q8_fine_to_extra,old.reference_change_bound]),'Direct audit mismatch: '+key)
                    require(actual<=bound+2e-9,'Reference triangle bound failed')
                else:require(not bool(old.prediction_finite),'Nonfinite audit flag mismatch')
                audit_rows.append(dict(study=study,model=key,id=r['id'],split=r['split'],finite=bool(np.isfinite(pred[i]).all()),fine_error_percent=100*base,extra_error_percent=100*actual,reference_difference_percent=100*delta,upper_bound_percent=100*bound))
    require(len(saved_a)==len(audit_rows)==2544,'Reference audit rows missing or duplicated')
    # Fixed main coverage plus any globally best median/P90/maximum baseline; this changes presentation only.
    focus=list(FOCUS)
    for split in SPLITS:
        rows=table[(table.study=='full')&(table.split==split)]
        for col in ('median_percent','p90_percent','maximum_percent'):
            finite=rows[np.isfinite(rows[col])]
            if len(finite):
                best=finite[col].min()
                for key in finite.loc[finite[col]==best,'model']:
                    if key not in focus:focus.append(key)
    coordinate=[]
    for key,item in data['full_report']['actual_operator_basis_change'].items():
        coordinate.append(dict(model=key,label=label(key),status='excluded' if 'excluded' in item else 'error' if 'error' in item else 'evaluated',**item))
    return dict(summary=table,geometry=pd.DataFrame(geometry),contrasts=contrast,metrics=metrics,blocks=blocks,audit=pd.DataFrame(audit_rows),mesh_audit=pd.DataFrame(mesh),coordinate=pd.DataFrame(coordinate),focus=focus)

def ecdf(ax,values,total,**kwargs):
    finite=np.sort(np.asarray(values)[np.isfinite(values)])
    if len(finite):ax.step(finite,np.arange(1,len(finite)+1)/total,where='post',**kwargs)
    return total-len(finite)

def positive_floor(values):
    positive=np.concatenate([np.asarray(v)[np.isfinite(v)&(np.asarray(v)>0)] for v in values])
    return max(float(positive.min())/3,1e-16) if len(positive) else 1e-16

def render(data,result,out):
    style();sp=data['splits'];keys=result['focus'];palette={k:COLORS.get(k,PALETTE[i%len(PALETTE)]) for i,k in enumerate(keys)}
    # The finite ECDF denominator remains the entire population; invalid cases are listed.
    fig,axs=plt.subplots(1,2,figsize=(WIDTH,4.5),sharey=True)
    floor=positive_floor([result['metrics']['full',k]['energy']*100 for k in keys]);energy_floor=floor
    energy_values=np.concatenate([result['metrics']['full',k]['energy']*100 for k in keys]);finite_energy=energy_values[np.isfinite(energy_values)]
    shared_energy_xlim=(floor,max(float(finite_energy.max())*1.3,floor*10))
    for ax,split,letter in zip(axs,SPLITS,'ab'):
        keep=sp==split;counts=[]
        for j,k in enumerate(keys):
            e=result['metrics']['full',k]['energy'][keep]*100
            nf=ecdf(ax,np.where(e==0,floor,e),int(keep.sum()),color=palette[k],ls=['-','--','-.',':'][j%4],label=label(k),lw=1.8 if k==PRIMARY else 1.25)
            if nf:counts.append(label(k)+': '+str(nf))
        ax.set_xscale('log');ax.set_xlim(*shared_energy_xlim);ax.set_ylim(0,1.02);clean(ax);ax.set_title(f'({letter}) {SPLIT_NAMES[split]} (n={keep.sum()})',loc='left')
        ax.set_xlabel('Worst-direction energy error (%)')
        ax.text(.02,.05,'Nonfinite predictions: '+('; '.join(counts) if counts else '0'),transform=ax.transAxes,fontsize=6.5,wrap=True)
    axs[0].set_ylabel('Empirical cumulative fraction')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.0))
    fig.subplots_adjust(left=.09,right=.985,top=.91,bottom=.34,wspace=.16);save(fig,out,'fig3d_01_energy_ecdf')
    # All signs remain visible: negative paired gain favors the comparator.
    comp=[k for k in keys if k!=PRIMARY];fig,axs=plt.subplots(1,2,figsize=(WIDTH,max(3.4,.29*len(comp)+1.2)),sharey=True)
    for ax,split,letter in zip(axs,SPLITS,'ab'):
        a=result['contrasts'].query('split==@split').set_index('comparator').loc[comp];v=a.median_gain_pp.to_numpy();lo=a.ci95_low_pp.to_numpy();hi=a.ci95_high_pp.to_numpy()
        ax.hlines(np.arange(len(comp)),lo,hi,color='#0072B2',lw=1.2);ax.plot(v,np.arange(len(comp)),'o',color='#0072B2',ms=3.8)
        ax.axvline(0,color='#333333',lw=.8);clean(ax);ax.set_title(f'({letter}) {SPLIT_NAMES[split]}',loc='left');ax.set_xlabel('Comparator minus Gram error\n(median paired difference, pp)')
        if 'finite_pairs' in a:
            counts=sorted(set(zip(a.finite_pairs.astype(int),a.n.astype(int))));count_text=', '.join(str(valid)+'/'+str(total) for valid,total in counts)
            ax.text(.98,.02,'Finite pairs: '+count_text,ha='right',va='bottom',transform=ax.transAxes,fontsize=6.5)
    axs[0].set_yticks(np.arange(len(comp)),[textwrap.fill(label(k),width=24) for k in comp]);axs[0].invert_yaxis()
    fig.subplots_adjust(left=.28,right=.98,top=.91,bottom=.16,wspace=.18);save(fig,out,'fig3d_02_paired_comparisons')
    # Separate observed/unobserved blocks by supervision protocol; never mix objective definitions.
    for protocol,num in [('response','03'),('projected','04')]:
        routes=[k for k,r in data['routes'].items() if r['study']==protocol and r['pair']=='quadratic_coarse_mid']
        routes.sort();fig,axs=plt.subplots(2,3,figsize=(WIDTH,5.9),sharey=True)
        floor=positive_floor([result['blocks'][k][b]*100 for k in routes for b in BLOCKS])
        block_xlim={}
        for block in BLOCKS:
            vals=np.concatenate([result['blocks'][k][block]*100 for k in routes]);vals=vals[np.isfinite(vals)]
            block_xlim[block]=(floor,max(float(vals.max())*1.3,floor*10)) if len(vals) else (floor,floor*10)
        for row,split in enumerate(SPLITS):
            keep=sp==split
            for col,(b,blabel) in enumerate(zip(BLOCKS,BLOCK_LABELS)):
                ax=axs[row,col]
                for j,k in enumerate(routes):
                    route=data['routes'][k];e=result['blocks'][k][b][keep]*100
                    name=route['family'].replace('_',' ')+' / '+('random' if route['strategy']=='random_three' else 'vertical')
                    ecdf(ax,np.where(e==0,floor,e),int(keep.sum()),color={'gram':'#0072B2','coordinate':'#D55E00','spectral':'#56B4E9','learned_scalar':'#009E73','global_scalar':'#7B61A8'}[route['family']],ls='-' if route['strategy']=='random_three' else '--',label=name,lw=1.2)
                role='observed' if col==0 or (col==2 and protocol=='response') else 'unobserved'
                ax.set_xscale('log');ax.set_xlim(*block_xlim[b]);ax.set_ylim(0,1.02);clean(ax);ax.set_title(f'({chr(97+row*3+col)}) {SPLIT_NAMES[split]}\n{role.capitalize()} block',loc='left',fontsize=8)
                ax.set_xlabel(blabel+' (%)',fontsize=8)
                if col==0:ax.set_ylabel('Cumulative fraction')
        fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.0))
        fig.subplots_adjust(left=.09,right=.99,top=.92,bottom=.22,wspace=.22,hspace=.47);save(fig,out,f'fig3d_{num}_{protocol}_load_blocks')
    # Exact prescribed 24-case Q8 fine-to-extra audit, with direct errors to both references.
    mesh=result['mesh_audit'].sort_values('id');fig,axs=plt.subplots(1,2,figsize=(WIDTH,3.3))
    for split,color in zip(SPLITS,('#0072B2','#D55E00')):
        mask=mesh.split==split;index=np.flatnonzero(mask.to_numpy())
        axs[0].scatter(index+1,mesh.loc[mask,'q8_fine_to_extra_percent'],s=19,c=color,label=SPLIT_NAMES[split])
    clean(axs[0]);axs[0].set_xlabel('Prespecified audit case');axs[0].set_ylabel('Q8 fine-to-extra energy difference (%)');axs[0].set_title('(a) Reference-mesh sensitivity (24 cases)',loc='left');axs[0].legend(frameon=False,fontsize=7)
    allxy=[]
    for k in (PRIMARY,PACKED,GLOBAL,Q8MID):
        a=result['audit'].query('study=="full" and model==@k');x=a.fine_error_percent.to_numpy();y=a.extra_error_percent.to_numpy();finite=np.isfinite(x)&np.isfinite(y)
        axs[1].scatter(x[finite],y[finite],s=14,alpha=.8,label=label(k),color=COLORS[k]);allxy.extend(x[finite]);allxy.extend(y[finite])
    positive=np.array(allxy);positive=positive[positive>0]
    if len(positive):lo,hi=positive.min()*.7,positive.max()*1.4;axs[1].plot([lo,hi],[lo,hi],color='#666666',ls=':',lw=.9);axs[1].set_xlim(lo,hi);axs[1].set_ylim(lo,hi)
    axs[1].set_xscale('log');axs[1].set_yscale('log');clean(axs[1]);axs[1].set_xlabel('Error relative to Q8 fine (%)');axs[1].set_ylabel('Error relative to Q8 extra (%)');axs[1].set_title('(b) Unchanged frozen predictions',loc='left');axs[1].legend(frameon=False,fontsize=6.8)
    fig.subplots_adjust(left=.1,right=.98,bottom=.18,top=.88,wspace=.45);save(fig,out,'fig3d_05_reference_audit')
    # Full-population median accuracy in two distinct norms, computed from saved matrices.
    table=result['summary'].query('study=="full"');fig,axs=plt.subplots(1,2,figsize=(WIDTH,3.7),sharex=True,sharey=True)
    for ax,split,letter in zip(axs,SPLITS,'ab'):
        a=table.query('split==@split');valid=np.isfinite(a.median_percent)&np.isfinite(a.median_frobenius_percent)
        ax.scatter(a.loc[valid,'median_frobenius_percent'],a.loc[valid,'median_percent'],s=15,color='#aaaaaa',alpha=.7,label='Other frozen methods')
        for k in keys:
            row=a[a.model==k].iloc[0]
            if np.isfinite([row.median_frobenius_percent,row.median_percent]).all():ax.scatter(row.median_frobenius_percent,row.median_percent,s=34,edgecolor='white',lw=.4,color=palette[k],label=label(k))
        ax.set_xscale('log');ax.set_yscale('log');clean(ax);ax.set_xlabel('Median canonical Frobenius error (%)');ax.set_title(f'({letter}) {SPLIT_NAMES[split]}',loc='left')
    axs[0].set_ylabel('Median worst-direction energy error (%)')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.02),fontsize=6.8)
    fig.subplots_adjust(left=.10,right=.98,top=.90,bottom=.32,wspace=.15);save(fig,out,'fig3d_06_energy_frobenius')
    # No split-specific coordinate claim: owner evaluated all 192 operators together.
    coord=result['coordinate'].set_index('model');chosen=[PRIMARY,PACKED,GLOBAL,SPECTRAL,ADDITIVE,'quadratic_coarse_mid__learned_scalar']
    fig,ax=plt.subplots(figsize=(WIDTH,3.0));yy=np.arange(len(chosen));note=[]
    for i,k in enumerate(chosen):
        if k not in coord.index or coord.loc[k,'status']!='evaluated':note.append(label(k)+': unavailable');continue
        row=coord.loc[k]
        for field,offset,color,marker in [('maximum',-.13,'#0072B2','o'),('canonicalized_known_A_maximum',.13,'#D55E00','s')]:
            v=float(row[field]);ax.scatter(max(v,1e-18),i+offset,c=color,marker=marker,s=22)
    ax.set_yticks(yy,[label(k) for k in chosen]);ax.invert_yaxis();ax.set_xscale('log');clean(ax)
    ax.plot([],[],'o',color='#0072B2',label='Intrinsic representation change');ax.plot([],[],'s',color='#D55E00',label='Known-transform canonicalization')
    ax.set_xlabel('Maximum relative energy discrepancy (fraction)');ax.set_title('Load-coordinate consistency: 192 cases, condition number 4',loc='left');ax.legend(frameon=False,loc='lower right',fontsize=7)
    if note:ax.text(.99,.98,'; '.join(note),ha='right',va='top',transform=ax.transAxes,fontsize=6)
    fig.subplots_adjust(left=.24,right=.985,top=.87,bottom=.19);save(fig,out,'fig3d_07_coordinate_consistency')
    return {'energy_ecdf_zero_floor_percent':energy_floor,'coordinate_zero_floor_fraction':1e-18,
      'ecdf_denominator':'Full population; missing/nonfinite predictions do not increase the displayed cumulative mass.',
      'frobenius_definition':'||sym(C_pred)-C_ref||_F / ||C_ref||_F in the canonical physical load coordinates; coordinate dependent.',
      'coordinate_scope':'All 192 cases pooled; Pinti exclusions and evaluation errors remain in the coordinate table.',
      'graph_scope':'Saved Pinti test predictions use one transductive graph containing all 192 unlabeled query anchors. Population panels partition those predictions; they do not rebuild graphs. Timing cohorts of 16 or one query are different.',
      'reference_scope':'24 fixed finer-mesh checks; no continuum or population-wide guarantee.'}

def tex_escape(value):
    return str(value).replace('\\',r'\textbackslash{}').replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')
def number(v):
    if pd.isna(v):return '--'
    if np.isposinf(v):return r'$\infty$'
    if np.isneginf(v):return r'$-\infty$'
    return f'{v:.4g}'

def metric_table(frame,caption,tablabel,long=False):
    env='longtable' if long else 'tabular';lines=[]
    if not long:lines += [r'\begin{table}[htbp]',r'\centering',r'\caption{'+caption+r'}',r'\label{'+tablabel+'}']
    lines += [r'\begingroup\scriptsize',r'\setlength{\tabcolsep}{3pt}',r'\begin{'+env+r'}{p{0.38\textwidth}rrrrrr}']
    if long:lines += [r'\caption{'+caption+r'}\label{'+tablabel+r'}\\']
    lines += [r'\toprule',r'Method & $n$ & Finite & Non-SPD & Median (\%) & P90 (\%) & Max. (\%)\\',r'\midrule']
    if long:lines += [r'\endfirsthead',r'\toprule',r'Method & $n$ & Finite & Non-SPD & Median (\%) & P90 (\%) & Max. (\%)\\',r'\midrule',r'\endhead']
    for _,r in frame.iterrows():lines.append(tex_escape(r.label)+' & '+' & '.join([str(int(r.n)),str(int(r.finite_count)),str(int(r.finite_nonSPD_count)),number(r.median_percent),number(r.p90_percent),number(r.maximum_percent)])+r'\\')
    lines += [r'\bottomrule',r'\end{'+env+'}',r'\endgroup']
    if not long:lines += [r'\end{table}']
    return '\n'.join(lines)+'\n'

def partial_block_table(frame,split):
    lines=[r'\begin{table}[htbp]',r'\centering\scriptsize',
      r'\caption{Q8-pair restricted-label routes on '+SPLIT_NAMES[split]+r'. Error columns are median percentages. PP and QQ use the energy norm; Cross uses the scaled cross-block norm. The objective column retains the original observed objective for each protocol and is not a common cross-protocol metric. Finite counts use the full population denominator.}',
      r'\label{tab:shell-blocks-'+split+'}',r'\setlength{\tabcolsep}{2.5pt}',
      r'\begin{tabular}{lllrrrrrr}',r'\toprule',
      r'Protocol & Loads & Family & Finite & Full & PP & QQ & Cross & Objective\\\midrule']
    for _,row in frame.sort_values(['protocol','strategy','family']).iterrows():
        vals=[tex_escape(row.protocol),row.strategy.replace('_three',''),tex_escape(row.family.replace('_',' ')),
          str(int(row.finite_count))+'/'+str(int(row.n)),number(row.median_percent)]
        vals += [number(row[b+'_median_percent']) for b in BLOCKS]
        vals += [number(row.observed_objective_median_percent)]
        lines.append(' & '.join(vals)+r'\\')
    lines += [r'\bottomrule\end{tabular}',r'\end{table}']
    return '\n'.join(lines)+'\n'

def export(data,result,out):
    for name,key in [('all_method_summary','summary'),('all_geometry_errors','geometry'),('paired_primary_contrasts','contrasts'),('reference_audit_all_methods','audit'),('reference_mesh_differences','mesh_audit'),('coordinate_consistency','coordinate')]:
        result[key].to_csv(out/(name+'.csv'),index=False,float_format='%.17g')
    for study in ('full','partial'):
        text=''
        for split in SPLITS:
            a=result['summary'].query('study==@study and split==@split').sort_values('model')
            caption=f'All {len(a)} frozen '+('full-data and fixed-control methods' if study=='full' else 'restricted-label routes')+' on '+SPLIT_NAMES[split]+'. Errors use the numerical Q8 fine reference. Non-SPD counts include finite predictions only; the finite column separately identifies nonfinite outputs.'
            text+=metric_table(a,caption,'tab:shell-'+study+'-'+split,True)+'\n'
        (out/('tables_shell_'+study+'_appendix.tex')).write_text(text)
    a=result['summary'].query('study=="full" and split=="test_ID"').set_index('model').loc[result['focus']].reset_index()
    b=result['summary'].query('study=="full" and split=="test_OOD"').set_index('model').loc[result['focus']].reset_index()
    (out/'table_shell_full_main.tex').write_text(metric_table(a,'Focused full-operator comparisons on 128 IID test geometries. Every method with the lowest median, P90 or maximum among all 54 methods is also retained.','tab:shell-full-iid')+'\n'+metric_table(b,'The same full-operator comparisons on 64 shifted geometries.','tab:shell-full-shift'))
    p=result['summary'].query('study=="partial" and pair=="quadratic_coarse_mid"')
    p.to_csv(out/'partial_q8_main_summary.csv',index=False,float_format='%.17g')
    # Original observed objectives remain separate from common block diagnostics.
    blocks=[]
    for key,values in result['blocks'].items():
        for i,gid in enumerate(data['ids']):blocks.append(dict(model=key,id=gid,split=data['splits'][i],protocol=data['routes'][key]['study'],**{k:100*v[i] for k,v in values.items()}))
    pd.DataFrame(blocks).to_csv(out/'all_partial_block_errors_percent.csv',index=False,float_format='%.17g')
    out.joinpath('table_shell_partial_main.tex').write_text('\n'.join(partial_block_table(p[p.split==split],split) for split in SPLITS))
    coords=result['coordinate'].fillna('');lines=[r'\begin{longtable}{p{.35\textwidth}rrp{.27\textwidth}}',r'\caption{Coordinate consistency for the complete test cohort. Exclusions and failed evaluations remain explicit.}\label{tab:shell-coordinate}\\',r'\toprule Method & Intrinsic maximum & Canonicalized maximum & Status\\\midrule\endhead']
    for _,r in coords.iterrows():
        numeric=r.status=='evaluated';v=number(float(r['maximum'])) if numeric else '--';c=number(float(r['canonicalized_known_A_maximum'])) if numeric else '--';status=r.status if numeric else str(r.get('excluded','') or r.get('error','') or r.status)
        lines.append(tex_escape(r.label)+' & '+v+' & '+c+' & '+tex_escape(status)+r'\\')
    lines += [r'\bottomrule\end{longtable}'];(out/'table_shell_coordinate_appendix.tex').write_text('\n'.join(lines)+'\n')

CAPTIONS={
 'fig3d_01_energy_ecdf':'Worst-direction relative energy errors on the fixed IID and shifted test populations. The empirical cumulative denominator includes all cases. Finite non-SPD predictions remain included; nonfinite counts are reported separately. The focused comparison retains the primary, strong Q8 controls and any overall best median/P90/maximum baseline. Pinti population curves partition one saved transductive prediction over all 192 unlabeled query anchors; separate timing cohorts are not assumed equivalent.',
 'fig3d_02_paired_comparisons':'Geometry-matched comparator error minus Gram error. Positive differences favor Gram; negative differences favor the comparator. Bars show unadjusted descriptive 95% percentile-bootstrap intervals conditional on finite matched pairs with 5000 draws and seed 993. Finite-pair counts and all comparisons appear in the accompanying tables.',
 'fig3d_03_response_load_blocks':'Errors in the PP, QQ and cross blocks for response-supervised Q8-pair routes. Three loads observe PP and cross responses; QQ remains unobserved. Common block metrics support a consistent evaluation, while the original anchor-whitened response objective is reported separately. Full population denominators retain missing cumulative mass; explicit finite/non-SPD counts accompany every route in the tables.',
 'fig3d_04_projected_load_blocks':'The same block evaluation for projected-supervised Q8-pair routes. The projected labels observe PP only; QQ and cross blocks remain unobserved. No full-operator identifiability or partial-model risk certificate follows from these diagnostics. Full population denominators retain missing cumulative mass; explicit finite/non-SPD counts accompany every route in the tables.',
 'fig3d_05_reference_audit':'The 24 prespecified Q8 fine-to-extra reference checks and direct errors of unchanged frozen predictions relative to each reference. No model is refitted for this audit. These finite-mesh checks do not establish exact continuum accuracy or a population-wide bound.',
 'fig3d_06_energy_frobenius':'Median errors in the worst-direction energy norm and the canonical-coordinate Frobenius norm, computed from identical saved predictions. Grey points retain the other frozen methods. Frobenius error depends on the chosen load coordinates; different norm rankings are retained.',
 'fig3d_07_coordinate_consistency':'Maximum intrinsic representation discrepancy and known-transform canonicalization control over all 192 test geometries for transformations with condition number four. This is a pooled cohort diagnostic; exact zeros appear at the stated plotting floor of 1e-18. Pinti exclusions and any failed checks remain explicit in the full coordinate table.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    require(not a.output.exists(),'Preserve earlier analysis; choose a fresh output directory')
    data=load_inputs(a.manifest);result=analyze(data) # All numerical/acceptance checks precede artifact creation.
    a.output.mkdir(parents=True);export(data,result,a.output);visual=render(data,result,a.output)
    (a.output/'figure_captions.json').write_text(json.dumps(CAPTIONS,indent=2)+'\n')
    includes=[]
    for name,caption in CAPTIONS.items():includes.append('\\begin{figure}[htbp]\n\\centering\n\\includegraphics[width=\\textwidth]{'+name+'.pdf}\n\\caption{'+tex_escape(caption)+'}\n\\label{fig:'+name+'}\n\\end{figure}\n')
    (a.output/'figures_shell.tex').write_text('\n'.join(includes))
    receipt=dict(status='CONFIRMED_DATA_RECOMPUTED_AND_RENDERED',manifest_sha256=sha(a.manifest),input_files=data['manifest']['files'],
      full_methods=54,partial_routes=52,confirmation_geometries=192,audit_geometries=24,audit_rows=len(result['audit']),
      figure_format=['vector PDF','vector SVG','600 dpi PNG'],focused_methods=result['focus'],scientific_limitations=visual,
      analysis_code_sha256={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('prepare_shell_figure_inputs.py'))},
      analysis_versions=dict(numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__),
      model_fits=0,model_deserializations=0,solver_launches=0,model_selection_performed=False,
      nonfinite_predictions=int(result['summary'].nonfinite_count.sum()),finite_nonSPD_predictions=int(result['summary'].finite_nonSPD_count.sum()),
      output_sha256={p.name:sha(p) for p in sorted(a.output.iterdir()) if p.is_file()})
    (a.output/'analysis_verification.json').write_text(json.dumps(sanitize(receipt),indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:receipt[k] for k in ('status','full_methods','partial_routes','confirmation_geometries','audit_rows','model_fits','solver_launches')}))
if __name__=='__main__':main()
