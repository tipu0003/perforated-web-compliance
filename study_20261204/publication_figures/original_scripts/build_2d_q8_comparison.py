"""Read-only 39+2 confirmation comparison with reviewed PLANE183 controls.

No fitting, new FE execution, threshold changes, warning-based case exclusion or
replacement of the frozen two-dimensional numerical reference occurs.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh,solve_triangular
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'continuum2d/confirmed'
Q8=ROOT/'q8_2d_reviewed'
OUT=ROOT/'figures_2d_q8_draft'
PRIMARY='mid_fine__gram_equivariant'
PACKED='mid_fine__packed_full_log_krr'
RICH='mid_fine__Richardson_linear_ref_p2'
Q8_MODELS=['quadratic_coarse_FEM','quadratic_mid_FEM']
SPLITS=['test_ID','test_shift']
SPLIT_NAMES={'test_ID':'Within-range IID','test_shift':'Larger openings'}
WIDTH=180/25.4


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(condition,message):
    if not condition:raise RuntimeError(message)
def write_json(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def metrics(prediction,reference):
    p=np.asarray(prediction,dtype=float);r=np.asarray(reference,dtype=float)
    require(p.shape==r.shape==(3,3) and np.isfinite(p).all() and np.isfinite(r).all(),'Invalid operator data')
    p=(p+p.T)/2;r=(r+r.T)/2
    require(np.linalg.eigvalsh(r)[0]>0,'Reference is not positive definite')
    energy=float(np.max(np.abs(eigvalsh(p-r,r,check_finite=True))))
    l=np.linalg.cholesky(r)
    w=solve_triangular(l,p-r,lower=True)
    w=solve_triangular(l,w.T,lower=True).T
    independent=float(np.max(np.abs(np.linalg.eigvalsh((w+w.T)/2))))
    require(abs(energy-independent)<5e-12,'Independent energy calculation disagrees')
    eigen=np.linalg.eigvalsh(p)
    return dict(energy_error=energy,frobenius_error=float(np.linalg.norm(p-r,'fro')/np.linalg.norm(r,'fro')),
                minimum_eigenvalue=float(eigen[0]),positive_definite=bool(eigen[0]>0),
                independent_energy_difference=abs(energy-independent))


def paired(comparator,primary):
    d=np.asarray(comparator)-np.asarray(primary)
    require(d.ndim==1 and len(d)>0 and np.isfinite(d).all(),'Invalid paired differences')
    rng=np.random.default_rng(993)
    draws=np.median(d[rng.integers(0,len(d),(5000,len(d)))],axis=1)
    return dict(median_paired_gain_percentage_points=float(np.median(d)),
        ci95_low_percentage_points=float(np.quantile(draws,.025)),ci95_high_percentage_points=float(np.quantile(draws,.975)),
        primary_better_count=int(np.sum(d>0)),comparator_better_count=int(np.sum(d<0)),ties=int(np.sum(d==0)),
        primary_better_fraction=float(np.mean(d>0)),bootstrap_seed=993,bootstrap_draws=5000,
        bootstrap_unit='geometry',simultaneous=False)


def aggregate(frame,columns):
    rows=[]
    for keys,group in frame.groupby(columns,sort=False):
        if not isinstance(keys,tuple):keys=(keys,)
        row=dict(zip(columns,keys));row.update(n=len(group),positive_definite_count=int(group.positive_definite.sum()),
            nonpositive_count=int((~group.positive_definite).sum()),minimum_eigenvalue=float(group.minimum_eigenvalue.min()),
            shape_warning_operators=int(group.shape_warning.sum()))
        for metric in ['energy','frobenius']:
            a=group[metric+'_error_percent'].to_numpy()
            row.update({metric+'_median_percent':float(np.median(a)),metric+'_p90_percent':float(np.quantile(a,.9)),
                        metric+'_maximum_percent':float(np.max(a))})
        rows.append(row)
    return pd.DataFrame(rows)


def contrasts(frame,models,label,reference):
    rows=[]
    for split in SPLITS:
        base=frame[(frame.model==PRIMARY)&(frame.split==split)].set_index('id')
        for model in models:
            if model==PRIMARY:continue
            other=frame[(frame.model==model)&(frame.split==split)].set_index('id').loc[base.index]
            for metric in ['energy','frobenius']:
                rows.append(dict(reference=reference,split=split,n=len(base),primary=PRIMARY,comparator=model,
                    comparator_label=label[model],metric=metric,
                    **paired(other[metric+'_error_percent'],base[metric+'_error_percent'])))
    return pd.DataFrame(rows)


def analyze():
    paths=[DATA/'test_evaluation/predictions.npz',DATA/'test_evaluation/metrics.csv',
           DATA/'test_evaluation/evaluation_report.json',DATA/'test/records.json',DATA/'reference_audit/records.json',
           DATA/'campaign_designs_v2.json',Q8/'records.json',Q8/'reviewed_acceptance.json',
           ROOT/'figures_2d_draft/all_models_confirmed_summary.csv']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    reviewed=json.loads(paths[7].read_text());qr=json.loads(paths[6].read_text())
    require(reviewed['status']=='ACCEPTED_AFTER_SPECIFIC_DIAGNOSTIC_REVIEW','Q8 batch lacks explicit reviewed acceptance')
    require(reviewed['records_sha256']==sha(paths[6]),'Reviewed operator bytes changed')
    require(reviewed['operators']==384 and reviewed['warning_headers']==29 and reviewed['affected_operators']==3 and reviewed['affected_geometries']==2,'Q8 review inventory changed')
    require(reviewed['cases_excluded']==0 and reviewed['inputs_modified']==0 and reviewed['model_errors_inspected'] is False,'Acceptance review changed experimental cases or used model errors')
    with np.load(paths[0],allow_pickle=False) as z:
        ids=z['ids'].astype(str);splits=z['splits'].astype(str);reference=z['reference'].copy()
        predictions={key:z[key].copy() for key in z.files if key!='reference' and z[key].shape==reference.shape}
    require(len(ids)==len(set(ids))==192 and len(predictions)==39,'Expected all 192 geometries and 39 frozen methods')
    require(dict(zip(*np.unique(splits,return_counts=True)))=={'test_ID':128,'test_shift':64},'Frozen split counts changed')
    report=json.loads(paths[2].read_text());require(report['primary_model']==PRIMARY and report['reference_level']=='refined_reference','Frozen primary/reference changed')
    ledger=json.loads(paths[5].read_text());ledger=ledger['designs'] if isinstance(ledger,dict) else ledger
    geometry={g['id']:g for g in ledger};test=json.loads(paths[3].read_text());testmap={(r['id'],r['level']):r for r in test}
    for i,gid in enumerate(ids):
        require(geometry[gid]['split']==splits[i],'Geometry split differs from frozen prediction')
        require(np.array_equal(reference[i],np.asarray(testmap[gid,'refined_reference']['C'])),'Reference matrix differs from confirmed records')
    mapping={(r['id'],r['level']):r for r in qr}
    require(len(qr)==len(mapping)==384 and set(mapping)=={(gid,level) for gid in ids for level in ['quadratic_coarse','quadratic_mid']},'Missing, duplicate or extra Q8 operators')
    warned=[]
    for (gid,level),r in mapping.items():
        require(all(r.get(k)==v for k,v in geometry[gid].items()),'Q8 geometry differs from frozen ledger: '+gid)
        require(r['element']=='PLANE183' and r['mesh_level']==level.replace('quadratic_',''),'Q8 formulation or mesh label changed')
        require(r['warning_review']['positive_mapping_review'] is True,'Missing positive-mapping review')
        require(np.linalg.eigvalsh(np.asarray(r['C']))[0]>0,'Reviewed Q8 operator is not positive definite')
        if r['warning_review']['shape_warning']:warned.append((gid,level))
    require(len(warned)==3 and len({gid for gid,level in warned})==2,'Per-case warning flags differ from review')
    require(set(warned)=={('dec04_test_shift_021','quadratic_coarse'),('dec04_test_shift_021','quadratic_mid'),('dec04_test_shift_000','quadratic_mid')},'Exact warned-operator identities changed')
    for model,level in zip(Q8_MODELS,['quadratic_coarse','quadratic_mid']):
        predictions[model]=np.asarray([mapping[gid,level]['C'] for gid in ids])
    old=pd.read_csv(paths[8]);labels=old.drop_duplicates('model').set_index('model').label.to_dict()
    labels.update(quadratic_coarse_FEM='Q8 coarse FE',quadratic_mid_FEM='Q8 middle FE')
    warnings=[dict(id=gid,level=level,split=geometry[gid]['split'],
        shape_warning_headers=len(mapping[gid,level]['warning_review']['warnings']),
        element_warning_count=len(mapping[gid,level]['warning_review']['element_aspect_ratios']),
        maximum_reported_aspect_ratio=max(mapping[gid,level]['warning_review']['element_aspect_ratios'].values()),
        retained_in_all_results=True) for gid,level in warned]
    rows=[]
    for model,matrices in predictions.items():
        for i,gid in enumerate(ids):
            stat=metrics(matrices[i],reference[i]);level=model.removesuffix('_FEM')
            warning=(gid,level) in warned
            rows.append(dict(id=gid,split=splits[i],model=model,label=labels[model],reference='refined_reference',
                energy_error_percent=100*stat.pop('energy_error'),frobenius_error_percent=100*stat.pop('frobenius_error'),
                shape_warning=warning,shape_warning_headers=len(mapping[gid,level]['warning_review']['warnings']) if warning else 0,
                ry_m=geometry[gid]['ry'],minimum_ligament_m=.5-geometry[gid]['ry']-abs(geometry[gid]['cy']),**stat))
    full=pd.DataFrame(rows);summary=aggregate(full,['model','label','split'])
    # Reproduce every old summary before appending the new fixed FE controls.
    max_disagreement=0.
    for row in old.to_dict('records'):
        new=summary[(summary.model==row['model'])&(summary.split==row['split'])].iloc[0]
        for prior,current in [('median_percent','energy_median_percent'),('p90_percent','energy_p90_percent'),('maximum_percent','energy_maximum_percent')]:
            diff=abs(row[prior]-new[current]);max_disagreement=max(max_disagreement,diff);require(diff<5e-10,'Previously reported method result changed')
    paired_full=contrasts(full,list(predictions),labels,'refined_reference')
    audit_records=json.loads(paths[4].read_text());index={gid:i for i,gid in enumerate(ids)}
    require(len(audit_records)==24 and len({r['id'] for r in audit_records})==24,'Expected the same 24 prescribed audit cases')
    require(sum(r['split']=='test_ID' for r in audit_records)==16 and sum(r['split']=='test_shift' for r in audit_records)==8,'Audit split counts changed')
    audit=[];bound_checks=0
    for ar in audit_records:
        gid=ar['id'];i=index[gid];ultra=np.asarray(ar['C']);delta=metrics(reference[i],ultra)['energy_error']
        for model,pred in predictions.items():
            stat=metrics(pred[i],ultra);original=full[(full.model==model)&(full.id==gid)].iloc[0]
            refined=original.energy_error_percent/100
            lower=max(0.,(1-delta)*refined-delta);upper=delta+(1+delta)*refined
            require(lower-5e-12<=stat['energy_error']<=upper+5e-12,'Reference-change energy bound failed')
            bound_checks+=1
            audit.append(dict(id=gid,split=ar['split'],model=model,label=labels[model],reference='ultra_reference',
                energy_error_percent=100*stat.pop('energy_error'),frobenius_error_percent=100*stat.pop('frobenius_error'),
                refined_energy_error_percent=original.energy_error_percent,refined_frobenius_error_percent=original.frobenius_error_percent,
                reference_difference_energy_percent=100*delta,energy_triangle_lower_percent=100*lower,energy_triangle_upper_percent=100*upper,
                shape_warning=bool(original.shape_warning),shape_warning_headers=int(original.shape_warning_headers),**stat))
    audit=pd.DataFrame(audit);audit_summary=aggregate(audit,['model','label','split'])
    audit_contrasts=contrasts(audit,list(predictions),labels,'ultra_reference_on_fixed_audit_subset')
    for name,value in hashes.items():require(sha(ROOT/name)==value,'Input changed during read-only analysis')
    return dict(predictions=predictions,ids=ids,splits=splits,reference=reference,labels=labels,full=full,summary=summary,
        contrasts=paired_full,audit=audit,audit_summary=audit_summary,audit_contrasts=audit_contrasts,warnings=pd.DataFrame(warnings),
        review=reviewed,hashes=hashes,validation=dict(original_methods=39,new_classical_controls=2,all_methods=41,
            test_geometries=192,q8_operators=384,full_method_geometry_rows=len(full),ultra_audit_geometries=24,
            all_method_ultra_rows=len(audit),energy_bound_checks=bound_checks,warning_headers=29,affected_operators=3,affected_geometries=2,
            positive_definite_full_outputs=int(full.positive_definite.sum()),positive_definite_ultra_audit_outputs=int(audit.positive_definite.sum()),
            cases_excluded=0,old_summary_max_abs_difference_percentage_points=max_disagreement,
            independent_energy_max_abs_difference=max(full.independent_energy_difference.max(),audit.independent_energy_difference.max()),
            input_hashes_unchanged=True,model_or_threshold_changed=False,continuum_guarantee=False))


def save_figure(fig,name):
    for ext in ['pdf','svg','png']:fig.savefig(OUT/(name+'.'+ext),dpi=300)
    plt.close(fig)


def clean(ax):
    ax.grid(axis='both',color='#dce2e6',lw=.45);ax.tick_params(direction='out',length=3,width=.6)


def limits(values):
    a=np.asarray(values);positive=a[a>0]
    require(len(positive)==len(a),'Log plot requires positive errors; preserve explicit zeros separately if encountered')
    return positive.min()/1.5,positive.max()*1.5


def plots(result):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':9,'axes.titlesize':9,
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,
        'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.axisbelow':True})
    full,summary=result['full'],result['summary'];labels=result['labels']
    main=[PRIMARY,PACKED,RICH,'fine_FEM','extra_FEM',*Q8_MODELS]
    colors={PRIMARY:'#0072B2',PACKED:'#D55E00',RICH:'#CC79A7','fine_FEM':'#888888','extra_FEM':'#222222',
            Q8_MODELS[0]:'#009E73',Q8_MODELS[1]:'#7B3FA2'}
    styles=['-','--',':',(0,(2,1)),(0,(5,1,1,1)),'-.',(0,(5,2))]
    xlim=limits(full[full.model.isin(main)].energy_error_percent)
    fig,axes=plt.subplots(1,2,figsize=(WIDTH,4.25),sharey=True)
    for ax,split,letter in zip(axes,SPLITS,'ab'):
        for model,style in zip(main,styles):
            a=np.sort(full[(full.model==model)&(full.split==split)].energy_error_percent)
            ax.step(a,np.arange(1,len(a)+1)/len(a),where='post',color=colors[model],ls=style,lw=1.6,label=labels[model])
        ax.set_xscale('log');ax.set_xlim(*xlim);ax.set_ylim(0,1.02);clean(ax)
        ax.set_title(f'({letter}) {SPLIT_NAMES[split]} (n={128 if split=="test_ID" else 64})',loc='left');ax.set_xlabel(r'Energy error $e_E$ (%)')
    axes[0].set_ylabel('Empirical cumulative probability')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.005))
    fig.subplots_adjust(left=.09,right=.985,top=.91,bottom=.27,wspace=.18);save_figure(fig,'fig2dq8_01_energy_ecdf')

    fig,axes=plt.subplots(2,2,figsize=(WIDTH,4.3),sharex='row')
    for ri,metric in enumerate(['energy','frobenius']):
        selected=result['contrasts'][(result['contrasts'].metric==metric)&result['contrasts'].comparator.isin(Q8_MODELS)]
        lo=min(0.,selected.ci95_low_percentage_points.min());hi=max(0.,selected.ci95_high_percentage_points.max())
        padding=.08*(hi-lo)
        for ci,split in enumerate(SPLITS):
            ax=axes[ri,ci];df=result['contrasts'];a=df[(df.split==split)&(df.metric==metric)].set_index('comparator').loc[Q8_MODELS]
            for j,model in enumerate(Q8_MODELS):
                r=a.loc[model];ax.hlines(j,r.ci95_low_percentage_points,r.ci95_high_percentage_points,color=colors[model],lw=1.8)
                ax.scatter(r.median_paired_gain_percentage_points,j,s=30,color=colors[model],zorder=3)
            ax.axvline(0,color='#444444',ls='--',lw=.8);ax.set_yticks([0,1],[labels[m] for m in Q8_MODELS]);ax.set_ylim(1.6,-.6)
            ax.set_xlim(lo-padding,hi+padding);clean(ax)
            metric_label='Frobenius' if metric=='frobenius' else 'energy'
            ax.set_title(f'({"abcd"[ri*2+ci]}) {SPLIT_NAMES[split]}, {metric_label}',loc='left')
            ax.set_xlabel('Median Q8 error − primary error\n(percentage points)')
    fig.subplots_adjust(left=.17,right=.985,top=.91,bottom=.14,wspace=.52,hspace=.8);save_figure(fig,'fig2dq8_02_paired_primary_Q8')

    am=[PRIMARY,PACKED,RICH,'extra_FEM',*Q8_MODELS]
    fig,axes=plt.subplots(2,2,figsize=(WIDTH,5.55),sharey=True)
    audit=result['audit'];audit_ids=set(audit.id);refined=aggregate(full[full.id.isin(audit_ids)],['model','label','split'])
    for ri,metric in enumerate(['energy','frobenius']):
        bound=limits(np.r_[refined[refined.model.isin(am)][metric+'_median_percent'],result['audit_summary'][result['audit_summary'].model.isin(am)][metric+'_median_percent']])
        for ci,split in enumerate(SPLITS):
            ax=axes[ri,ci];a=refined[refined.split==split].set_index('model').loc[am];b=result['audit_summary'][result['audit_summary'].split==split].set_index('model').loc[am]
            x=a[metric+'_median_percent'];y=b[metric+'_median_percent'];yy=np.arange(len(am))
            for j,(xx,vv) in enumerate(zip(x,y)):ax.plot([xx,vv],[j,j],color='#b0bac2',lw=1.2)
            ax.scatter(x,yy,s=25,facecolors='white',edgecolors='#D55E00',label='Refined reference')
            ax.scatter(y,yy,s=24,color='#0072B2',marker='s',label='Ultra reference')
            ax.set_xscale('log');ax.set_xlim(*bound);ax.set_yticks(yy,[labels[m].replace('$p=2$','p=2').replace('Richardson ','Richardson\n') for m in am]);ax.set_ylim(len(am)-.4,-.6)
            clean(ax);ax.set_title(f'({"abcd"[ri*2+ci]}) {SPLIT_NAMES[split]} (n={16 if split=="test_ID" else 8})',loc='left')
            ax.set_xlabel(f'Median {"Frobenius" if metric=="frobenius" else metric} error (%)')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.subplots_adjust(left=.29,right=.985,top=.94,bottom=.13,wspace=.2,hspace=.55);save_figure(fig,'fig2dq8_03_direct_reference_audit')

    # All cases appear; circles with a black outline mark reviewed shape warnings.
    fig,axes=plt.subplots(2,2,figsize=(WIDTH,5.4))
    vals=full[full.model.isin([PRIMARY,*Q8_MODELS])].energy_error_percent;bound=limits(vals)
    for ri,split in enumerate(SPLITS):
        base=full[(full.model==PRIMARY)&(full.split==split)].set_index('id')
        for ci,model in enumerate(Q8_MODELS):
            ax=axes[ri,ci];a=full[(full.model==model)&(full.split==split)].set_index('id').loc[base.index]
            ax.scatter(a.energy_error_percent,base.energy_error_percent,s=19,color=colors[model],alpha=.8)
            flag=a.shape_warning.to_numpy()
            if flag.any():ax.scatter(a.energy_error_percent.to_numpy()[flag],base.energy_error_percent.to_numpy()[flag],s=70,facecolors='none',edgecolors='#111111',lw=1.2,label='Reviewed shape warning')
            ax.plot(bound,bound,color='#555555',ls='--',lw=.8);ax.set(xscale='log',yscale='log',xlim=bound,ylim=bound)
            ax.set_xlabel(labels[model]+' energy error (%)');ax.set_ylabel('Gram primary energy error (%)');clean(ax)
            ax.set_title(f'({"abcd"[ri*2+ci]}) {SPLIT_NAMES[split]}',loc='left')
    fig.legend(*axes[1,0].get_legend_handles_labels(),loc='lower center',frameon=False,bbox_to_anchor=(.5,.008))
    fig.subplots_adjust(left=.105,right=.985,top=.94,bottom=.15,wspace=.33,hspace=.47);save_figure(fig,'fig2dq8_04_all_cases_and_warnings')

    order=['analytical_beam','geometry__geometry_only_spd','geometry__beam_anchor_spd','coarse_FEM','mid_FEM','fine_FEM','extra_FEM',*Q8_MODELS]
    for prefix in ['coarse_mid__','mid_fine__','three_mesh__']:order += [m for m in result['predictions'] if m.startswith(prefix)]
    require(len(order)==len(set(order))==41,'Complete method plot omitted or duplicated a method')
    for metric,filename in [('energy','fig2dq8_A01_all_41_energy'),('frobenius','fig2dq8_A02_all_41_frobenius')]:
        fig,axes=plt.subplots(1,2,figsize=(WIDTH,8.8),sharey=True);yy=np.arange(len(order))
        bound=limits(summary[[metric+'_median_percent',metric+'_p90_percent',metric+'_maximum_percent']].to_numpy().ravel())
        for ax,split,letter in zip(axes,SPLITS,'ab'):
            a=summary[summary.split==split].set_index('model').loc[order]
            med=a[metric+'_median_percent'];p90=a[metric+'_p90_percent'];mx=a[metric+'_maximum_percent']
            ax.hlines(yy,med,mx,color='#b6bec6',lw=.8)
            ax.scatter(med,yy,s=13,c='#0072B2',label='Median',zorder=3)
            ax.scatter(p90,yy,s=17,c='#D55E00',marker='|',label='90th percentile',zorder=3)
            ax.scatter(mx,yy,s=13,facecolors='white',edgecolors='#555555',lw=.65,label='Maximum',zorder=3)
            ax.set_xscale('log');ax.set_xlim(*bound);ax.set_ylim(len(order)-.4,-.6);clean(ax)
            ax.set_title(f'({letter}) {SPLIT_NAMES[split]}',loc='left');ax.set_xlabel(f'{metric.capitalize()} error (%)')
            for j,m in enumerate(order):
                if m==PRIMARY:ax.axhspan(j-.45,j+.45,color='#E8F4FB',zorder=0)
                if m in Q8_MODELS:ax.axhspan(j-.45,j+.45,color='#F1EDF8',zorder=0)
        axes[0].set_yticks(yy,[labels[m].replace('$p=2$','p=2') for m in order]);axes[0].tick_params(axis='y',labelsize=7.4)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
        fig.subplots_adjust(left=.42,right=.985,top=.96,bottom=.09,wspace=.18);save_figure(fig,filename)


def write_outputs(result):
    OUT.mkdir(exist_ok=True)
    for name,key in [('all_41_geometry_errors.csv','full'),('all_41_summary.csv','summary'),
                     ('all_40_primary_paired_contrasts.csv','contrasts'),('all_41_ultra_audit_errors.csv','audit'),
                     ('all_41_ultra_audit_summary.csv','audit_summary'),('all_40_ultra_primary_contrasts.csv','audit_contrasts'),
                     ('reviewed_warning_operators.csv','warnings')]:
        result[key].to_csv(OUT/name,index=False,float_format='%.17g')
    result['summary'][result['summary'].model.isin([PRIMARY,PACKED,RICH,*Q8_MODELS])].to_csv(OUT/'primary_and_Q8_summary.csv',index=False,float_format='%.17g')
    result['contrasts'][result['contrasts'].comparator.isin(Q8_MODELS)].to_csv(OUT/'primary_Q8_paired_contrasts.csv',index=False,float_format='%.17g')
    captions={
        'fig2dq8_01_energy_ecdf':'Worst-direction relative energy errors for the unchanged Gram primary, selected frozen comparators and both PLANE183 Q8 controls. Each panel contains all 128 IID or 64 larger-opening geometries. The reference remains the confirmed refined PLANE182 operator. Q8 coarse and middle use nominal corner-mesh sizes 0.22 m and 0.15 m, respectively. All reviewed shape warnings remain included. Numerical-reference agreement does not establish continuum accuracy.',
        'fig2dq8_02_paired_primary_Q8':'Geometry-paired Q8 error minus Gram-primary error. Positive values favor the primary and negative values favor Q8. Points show the median of per-geometry differences; bars show unadjusted percentile 95% intervals from 5000 geometry bootstrap draws, seed 993. Energy and relative Frobenius errors appear separately. These are descriptive individual comparisons, not simultaneous claims across methods or populations.',
        'fig2dq8_03_direct_reference_audit':'Direct recomputation of energy and Frobenius errors against the refined and ultra PLANE182 references on the same prescribed 16 IID and eight shifted audit geometries. Lines join medians for identical samples. Errors are recalculated from matrices; differences of previously reported error magnitudes do not substitute for this calculation. Both references remain finite numerical approximations.',
        'fig2dq8_04_all_cases_and_warnings':'All individual Gram-primary and Q8-control energy errors. Points below the equality line favor the primary. Black outlined markers identify the three Q8 operators with reviewed aspect-ratio warnings across two shifted geometries; no point is removed or replaced. The complete batch retained 29 warning headers: 24 element warnings, three case summaries and two worker performance advisories. Geometry/algebra acceptance does not imply reference-level accuracy or stress convergence.',
        'fig2dq8_A01_all_41_energy':'Complete 41-method/configuration energy comparison: all 39 frozen methods plus Q8 coarse and middle FE. Markers show median, P90 and maximum against the unchanged refined reference. Connecting lines show ranges, not confidence intervals. Rows follow input/method groups, not a ranking chosen after seeing results. The original primary and new Q8 controls are highlighted separately; all cases and warnings remain.',
        'fig2dq8_A02_all_41_frobenius':'Complete relative Frobenius comparison for the same 41 methods and geometries. The metric is ||C_hat-C_ref||_F/||C_ref||_F in the fixed physical port coordinates; unlike the generalized energy metric, it is coordinate dependent. Median, P90 and maximum use every case. These empirical positive-definiteness checks do not confer a general SPD guarantee on additive methods.'}
    (OUT/'figure_captions.md').write_text('\n\n'.join('## '+k+'\n\n'+v for k,v in captions.items())+'\n')
    write_json(OUT/'analysis_validation.json',{**result['validation'],'input_sha256':result['hashes'],'analysis_script_sha256':sha(__file__)})
    write_json(OUT/'comparison_summary.json',dict(primary=PRIMARY,reference='refined_reference',
        error_unit='percent',paired_difference_unit='percentage points',summary=result['summary'].to_dict('records'),
        q8_primary_contrasts=result['contrasts'][result['contrasts'].comparator.isin(Q8_MODELS)].to_dict('records'),
        q8_ultra_audit=result['audit_summary'][result['audit_summary'].model.isin([PRIMARY,*Q8_MODELS])].to_dict('records'),
        warnings=dict(total_headers=29,shape_affected_operators=3,shape_affected_geometries=2,cases_excluded=0,
                      interpretation='Completed with reviewed aspect-ratio warnings; concurrent times are not speedup measurements'),
        continuum_guarantee=False,model_selection_or_calibration_changed=False))
    def fmt(v):return f'{v:.7g}'
    lines=['# Q8 controls added to frozen 2D confirmation\n',
        'The comparison retains all 39 frozen methods and adds two fixed PLANE183 controls. It uses the original primary, reference, 128 IID cases and 64 larger-opening cases. All errors are percentages. No model, calibration threshold, geometry or mesh was changed.\n',
        'Q8 middle FE has lower full-test energy median, P90 and maximum than the frozen Gram primary in both populations. The paired energy intervals favor Q8 middle in both populations. Gram improves on Q8 coarse for IID energy and Frobenius errors, while Q8 coarse has lower shifted median errors. The small ultra-reference audit changes the IID median ordering between Gram and Q8 middle, so no reference-independent or universal superiority claim follows. Matched complete-workflow timing remains a separate requirement.\n',
        '| Method | Population | Energy median / P90 / max (%) | Frobenius median / P90 / max (%) | SPD / n |',
        '|---|---|---:|---:|---:|']
    for model in [PRIMARY,PACKED,RICH,*Q8_MODELS]:
        for split in SPLITS:
            r=result['summary'].query('model==@model and split==@split').iloc[0]
            energy=' / '.join(fmt(r['energy_'+x+'_percent']) for x in ['median','p90','maximum'])
            frob=' / '.join(fmt(r['frobenius_'+x+'_percent']) for x in ['median','p90','maximum'])
            lines.append(f"| {result['labels'][model]} | {SPLIT_NAMES[split]} | {energy} | {frob} | {r.positive_definite_count}/{r.n} |")
    lines += ['\n## Paired comparisons\n','Positive differences below favor the frozen Gram primary. Each interval is a descriptive, unadjusted 95% geometry-bootstrap interval for the median paired difference.\n',
        '| Q8 control | Population | Metric | Median gain (percentage points) | 95% interval | Primary better / n |',
        '|---|---|---|---:|---:|---:|']
    for r in result['contrasts'][result['contrasts'].comparator.isin(Q8_MODELS)].to_dict('records'):
        lines.append(f"| {r['comparator_label']} | {SPLIT_NAMES[r['split']]} | {r['metric']} | {fmt(r['median_paired_gain_percentage_points'])} | [{fmt(r['ci95_low_percentage_points'])}, {fmt(r['ci95_high_percentage_points'])}] | {r['primary_better_count']}/{r['n']} |")
    lines += ['\n## Direct ultra-reference audit\n','The same 24 prescribed audit cases enter direct matrix-error recomputation. Both Q8 levels and all 39 prior methods remain included. No continuum-error guarantee follows.\n',
        '| Method | Population | Ultra energy median / P90 / max (%) | Ultra Frobenius median / P90 / max (%) |',
        '|---|---|---:|---:|']
    for model in [PRIMARY,*Q8_MODELS]:
        for split in SPLITS:
            r=result['audit_summary'].query('model==@model and split==@split').iloc[0]
            e=' / '.join(fmt(r['energy_'+x+'_percent']) for x in ['median','p90','maximum'])
            f=' / '.join(fmt(r['frobenius_'+x+'_percent']) for x in ['median','p90','maximum'])
            lines.append(f"| {result['labels'][model]} | {SPLIT_NAMES[split]} | {e} | {f} |")
    lines += ['\n## Retained warnings\n','All 384 Q8 operators remain. The batch retained 29 warning headers: 24 element aspect-ratio warnings, three case shape summaries and two worker performance advisories. Three operators from two shifted geometries carry shape-warning flags in the per-case tables and plots. No warning-free, stress-convergence or speedup claim is made.\n']
    (OUT/'interpretation.md').write_text('\n'.join(lines)+'\n')
    (OUT/'data_dictionary.md').write_text('''# Reproducible 2D Q8 comparison data

`all_41_geometry_errors.csv` contains one row per frozen method/configuration and test geometry (41 × 192 = 7872 rows). `energy_error_percent` equals 100 times the largest absolute generalized eigenvalue of `(C_pred − C_ref, C_ref)`. `frobenius_error_percent` equals `100 ||C_pred − C_ref||_F / ||C_ref||_F` in the fixed physical port coordinates. The latter depends on the coordinates. `minimum_eigenvalue` uses the operator units nm/N. `positive_definite` reports an empirical check of the symmetrized operator, not a general guarantee for the method.

`all_41_summary.csv` groups those rows by model and population. It reports NumPy linear-interpolated quantiles, the observed maximum, SPD counts and the number of reviewed shape-warning operators. The model label is a reader label; `model` is the exact frozen key. The Q8 model keys identify classical PLANE183 solves and carry no trained correction.

`all_40_primary_paired_contrasts.csv` contains the 40 competitors versus the unchanged primary, two populations and two metrics (160 rows). Every difference is competitor error minus primary error for the same geometry, in percentage points. Positive values favor the primary. The statistic is the median of these differences, not the difference between marginal medians. Intervals use 5000 geometry bootstrap draws, seed 993, and are descriptive unadjusted percentile intervals. No simultaneous coverage is claimed.

`all_41_ultra_audit_errors.csv` recomputes errors directly against ultra-reference matrices for the same prescribed 16 IID and eight shifted cases (984 rows). Columns prefixed `refined_` retain errors for exactly those cases against the unchanged confirmation reference. The energy triangle bounds use the computed matrix difference between the two references; all 984 checks pass. The associated summary and paired tables use only this fixed audit subset. Both references are finite numerical approximations.

`shape_warning` identifies three Q8 operators across two shifted geometries. `shape_warning_headers` counts the associated element and case-summary warnings. The 27 geometry-assigned headers plus two worker performance advisories give the reviewed batch total of 29. The latter two advisories do not receive fabricated geometry assignments. All operators and all geometries remain included. `reviewed_warning_operators.csv` lists the exact affected IDs and reported aspect ratios. Acceptance addresses geometry and algebra only; it does not imply stress convergence or measured speedup.

`analysis_validation.json` records input hashes, counts, source-summary reproduction and independent Cholesky-whitened energy checks. All written outputs are derived locally from the reviewed records and frozen predictions; the script does not fit models, readjust thresholds, execute FE solves, or overwrite original figures.
''')


if __name__=='__main__':
    result=analyze();write_outputs(result);plots(result)
    print(json.dumps(result['validation'],indent=2))
