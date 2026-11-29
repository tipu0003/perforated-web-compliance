import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,csv,shutil,time,zipfile,html
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Ellipse,FancyBboxPatch
from matplotlib.ticker import PercentFormatter
from scipy.stats import spearmanr
import joblib
from fit_multifidelity import records,arrays,make_context,predict,energy,frob,norm,PAIRS
root=Path(__file__).resolve().parent
out=root/'Publication_Package';out.mkdir(exist_ok=True)
figdir=out/'Figures';figdir.mkdir(exist_ok=True)
tab=out/'Tables';tab.mkdir(exist_ok=True)
datadir=out/'Dataset';datadir.mkdir(exist_ok=True)
ml=root/'MF_ML'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.titlesize':12,'axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.20,'legend.frameon':False,'savefig.facecolor':'white','figure.facecolor':'white','svg.fonttype':'none','axes.formatter.use_mathtext':True})
blue='#176b93';orange='#d16a36';green='#258579';violet='#7b63a6';grey='#69757f';red='#b5464c';pale='#e5eaf0'
colors=[blue,orange,green,violet,grey,red]
splits=['confirm_ID','confirm_OOD'];short={'confirm_ID':'ID','confirm_OOD':'Large-opening'}
splitlabels={'train':'Original fitting','validation':'Original validation','test_ID':'Development ID','test_OOD':'Development large openings','confirm_ID':'Fresh ID','confirm_OOD':'Fresh large openings'}
allr=records(['full','mf_develop','mf_confirm','mesh','mf_extra'])
lev=['vcoarse','coarse','mid','fine','extra'];levlab=['Very coarse','Coarse','Intermediate','Fine','Extra-fine']
ii,jj=np.triu_indices(3)
rows=[];basis=[]
for gid,rr in sorted(allr.items()):
    for l,v in rr.items():
        A=np.array(v['C'])
        row={k:v[k] for k in ['id','split','L','cx','ry','rx','cy','level','nnodes','nelems','minjac','reciprocity','min_eigen']}
        row.update(dict(cx_over_L=v['cx']/v['L'],rx_over_ry=v['rx']/v['ry'],gap_top=.5-v['ry']-v['cy'],gap_bottom=.5-v['ry']+v['cy'],thickness_m=.012,E_Pa=2e11,nu=.3))
        for i,j in zip(ii,jj):row[f'C{i+1}{j+1}_nm_per_N']=A[i,j]
        rows.append(row)
        for j in range(3):
            basis.append(dict(id=gid,split=v['split'],level=l,load_port=j+1,force_N=10000.,u1_mm=A[0,j]*.01,u2_mm=A[1,j]*.01,u3_mm=A[2,j]*.01))
df=pd.DataFrame(rows);df.to_csv(datadir/'geometry_mesh_compliance.csv',index=False)
pd.DataFrame(basis).to_csv(datadir/'basis_load_responses.csv',index=False)
geometry=df[df.level=='fine'].copy();geometry.to_csv(datadir/'geometry_catalogue.csv',index=False)
for p in ['confirmation_performance.csv','confirmation_geometry_errors.csv','bootstrap_intervals.csv','signed_load_errors.csv','validation_performance.csv','validation_search.csv','gate_results.json','locked_method.json','benchmark_timing.json']:
    if (ml/p).exists():shutil.copy2(ml/p,tab/p)
for p in ['confirmation_predictions.npz','locked_models.joblib']:shutil.copy2(ml/p,datadir/p)
mixed=pd.read_csv(root/'Verification'/'independent_mixed_load_verification.csv');mixed.to_csv(tab/'independent_mixed_load_verification.csv',index=False)
a=np.load(ml/'confirmation_predictions.npz');ids=a['ids'];Y=a['Y'];sp=a['split'];idxs={s:np.flatnonzero(sp==s) for s in splits}
P=a['PROPOSED'];pidx={k:i for i,k in enumerate(ids)};g=geometry.set_index('id').loc[ids].reset_index();r=g.ry.to_numpy()
performance=pd.read_csv(ml/'confirmation_performance.csv');errs=pd.read_csv(ml/'confirmation_geometry_errors.csv');boot=pd.read_csv(ml/'bootstrap_intervals.csv');loads=pd.read_csv(ml/'signed_load_errors.csv')
selected={'analytical':'Analytical beam','vcoarse_FEM':'Very coarse FE','coarse_FEM':'Coarse FE','mid_FEM':'Intermediate FE','C_M__Richardson_linear':'Richardson (linear)','C_M__Richardson_log':'Richardson (log)','C_M__global_log_scale':'Global log correction','C_M__one_grid':'One-grid ML','C_M__two_grid_raw':'Additive two-grid ML','VC_C__normalized_residual':'Two-grid ML (VC+C)','PROPOSED':'Proposed (C+M)'}
primary=['analytical','coarse_FEM','mid_FEM','C_M__Richardson_log','C_M__global_log_scale','C_M__one_grid','C_M__two_grid_raw','PROPOSED']
dfp=performance[performance.model.isin(selected)].copy();dfp['method']=dfp.model.map(selected)
for c in ['median_energy','p90_energy','max_energy','median_frobenius','p90_frobenius','median_load_displacement','p90_load_displacement','median_sample_energy']:dfp[c+'_pct']=100*dfp[c]
dfp.to_csv(tab/'main_performance_table.csv',index=False)
# A single row for each geometry, model and predicted matrix.
predrows=[]
for name in a.files:
    if name in ['ids','split','Y']:continue
    for k,id in enumerate(ids):
        row=dict(id=id,split=sp[k],model=name)
        row.update({f'C{i+1}{j+1}_nm_per_N':a[name][k,i,j] for i,j in zip(ii,jj)})
        predrows.append(row)
pd.DataFrame(predrows).to_csv(datadir/'confirmation_predicted_operators.csv',index=False)
# Compare convergence to independent extra-fine meshes; include original development and confirmation separately.
conv=[]
for id,rr in allr.items():
    if 'extra' not in rr:continue
    E=np.array(rr['extra']['C'])
    for l in ['vcoarse','coarse','mid','fine']:
        Q=np.array(rr[l]['C'])
        conv.append(dict(id=id,split=rr[l]['split'],level=l,nnodes=rr[l]['nnodes'],nelems=rr[l]['nelems'],ry=rr[l]['ry'],energy_error=float(energy(Q[None],E[None])[0]),frobenius_error=float(frob(Q[None],E[None])[0])))
    if id in pidx:
        Q=P[pidx[id]]
        conv.append(dict(id=id,split=rr['fine']['split'],level='proposed',nnodes=np.nan,nelems=np.nan,ry=rr['fine']['ry'],energy_error=float(energy(Q[None],E[None])[0]),frobenius_error=float(frob(Q[None],E[None])[0])))
conv=pd.DataFrame(conv);conv.to_csv(tab/'extra_fine_convergence.csv',index=False)
convsum=conv.groupby(['split','level']).agg(n=('energy_error','size'),median_energy=('energy_error','median'),max_energy=('energy_error','max'),median_frob=('frobenius_error','median'),max_frob=('frobenius_error','max')).reset_index()
convsum.to_csv(tab/'extra_fine_convergence_summary.csv',index=False)
# Paired geometric bootstrap (do not resample individual load vectors as independent samples).
rng=np.random.default_rng(721);paired=[]
for s,idx in idxs.items():
    e=energy(P[idx],Y[idx]);samples=rng.integers(0,len(idx),size=(5000,len(idx)))
    for b in ['coarse_FEM','mid_FEM','C_M__Richardson_log','C_M__global_log_scale','C_M__two_grid_raw','C_M__one_grid']:
        q=energy(a[b][idx],Y[idx]);delta=q-e
        bs=np.median(delta[samples],axis=1)
        paired.append(dict(split=s,baseline=b,n=len(idx),median_paired_improvement_pp=100*np.median(delta),ci_low_pp=100*np.quantile(bs,.025),ci_high_pp=100*np.quantile(bs,.975),fraction_better=float(np.mean(delta>0))))
paired=pd.DataFrame(paired);paired.to_csv(tab/'paired_bootstrap_comparison.csv',index=False)
# Candidate 1 failure is preserved in the audit.
old=np.load(root/'ML'/'predictions.npz');screen=[]
for s in ['test_ID','test_OOD']:
    sel=(old['split']==s)&(old['ids']!='test_OOD_000')
    for name in ['analytical','coarse_FEM','direct_raw','direct_SPD','additive_analytical','proposed_log_SPD','coarse_log_SPD']:
        x=old[name][sel];y=old['Y'][sel];ok=np.isfinite(x).all(axis=(1,2));e=energy(x[ok],y[ok])
        screen.append(dict(split=s,model=name,n=int(sel.sum()),finite=int(ok.sum()),median_energy=float(np.median(e)),p90_energy=float(np.quantile(e,.9)),nonfinite=int((~ok).sum()),nonSPD_finite=int(np.sum(np.linalg.eigvalsh(x[ok])[:,0]<=0))))
screen=pd.DataFrame(screen);screen.to_csv(tab/'candidate1_screening_failure.csv',index=False)
# Inference-only timing uses dummy reference equal to the anchor; confirms fine target is not needed online.
locked=json.loads((ml/'locked_method.json').read_text());fits=joblib.load(ml/'locked_models.joblib')
rr=records(['mf_confirm']);i2,s2,g2,mm,xx=arrays(rr);assert np.array_equal(i2,ids)
dummy=mm.copy();dummy['fine']=mm['mid'];q=make_context(dummy,xx,'C_M');mdl=fits['C_M__normalized_residual']
assert np.allclose(predict(q,mdl),P,rtol=1e-10,atol=1e-10)
times=[]
for _ in range(30):
    t=time.perf_counter();v=predict(make_context(dummy,xx,'C_M'),mdl);times.append(time.perf_counter()-t)
inf=float(np.median(times))/len(ids)
timing=pd.DataFrame(json.loads((ml/'benchmark_timing.json').read_text()))
timing['inference_s_per_geometry']=np.where(timing.workflow=='fine_only',0,inf)
timing['total_wall_s_per_geometry']=timing.wall_s_per_geometry+timing.inference_s_per_geometry
timing.to_csv(tab/'computational_cost.csv',index=False)
# Geometry-level dataset summary
stats=geometry.groupby('split').agg(geometries=('id','size'),L_min=('L','min'),L_max=('L','max'),ry_min=('ry','min'),ry_max=('ry','max'),aspect_min=('rx_over_ry','min'),aspect_max=('rx_over_ry','max'),min_ligament=('gap_top','min')).reset_index()
stats.to_csv(tab/'dataset_summary.csv',index=False)
df.groupby('level').agg(models=('id','size'),min_nodes=('nnodes','min'),median_nodes=('nnodes','median'),max_nodes=('nnodes','max'),min_elements=('nelems','min'),median_elements=('nelems','median'),max_elements=('nelems','max'),min_jacobian=('minjac','min'),max_reciprocity=('reciprocity','max'),min_eigen=('min_eigen','min')).reset_index().to_csv(tab/'mesh_and_physical_checks.csv',index=False)
# Publication figures
manifest=[]
def save(fig,num,slug,desc):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    for ax in fig.axes:
        for scale,lim,axis in [(ax.get_xscale(),ax.get_xlim(),ax.xaxis),(ax.get_yscale(),ax.get_ylim(),ax.yaxis)]:
            if scale!='log':continue
            lo,hi=sorted(lim)
            ticks=[m*10.**k for k in range(int(np.floor(np.log10(lo)))-1,int(np.ceil(np.log10(hi)))+1) for m in [1,2,5] if lo<=m*10.**k<=hi]
            if len(ticks)>6:ticks=[x for x in ticks if abs(np.log10(x)-round(np.log10(x)))<1e-7]
            if len(ticks)>=2:
                axis.set_major_locator(FixedLocator(ticks))
                axis.set_major_formatter(FuncFormatter(lambda v,pos: f'{v:g}' if .001<=v<10000 else f'{v:.0e}'))
            axis.set_minor_formatter(NullFormatter())
    name=f'{num:02d}_{slug}'
    fig.savefig(figdir/(name+'.png'),dpi=350,bbox_inches='tight',pad_inches=.12)
    fig.savefig(figdir/(name+'.svg'),bbox_inches='tight',pad_inches=.12)
    plt.close(fig);manifest.append(dict(number=num,filename=name,caption=desc));print('FIG',name,flush=True)
def graph(title,x,y,size=(7.4,4.1)):
    fig,ax=plt.subplots(figsize=size,layout='constrained');ax.set(title=title,xlabel=x,ylabel=y);return fig,ax
def e(name):return energy(a[name],Y)
def note(ax,txt,x=.03,y=.97):ax.text(x,y,txt,transform=ax.transAxes,va='top',ha='left',fontsize=9,bbox=dict(boxstyle='round,pad=.35',facecolor='white',edgecolor='#c2ccd3',alpha=.9))
# 1: schematic of method
fig,ax=plt.subplots(figsize=(11.5,4.3),layout='constrained');ax.axis('off');ax.set_xlim(0,12);ax.set_ylim(0,4.4)
boxes=[(.2,2.65,2.15,1.0,'Geometry + three\nload ports',grey),(2.85,3.1,2.1,.8,'Coarse ANSYS\noperator',blue),(2.85,1.8,2.1,.8,'Intermediate ANSYS\noperator',blue),(5.48,2.35,2.2,1.05,'Whitened log\nmesh discrepancy',green),(8.12,2.35,1.75,1.05,'Kernel ridge\nresidual',violet),(10.25,2.35,1.55,1.05,'SPD output\noperator',green)]
for x,y,w,h,t,c in boxes:
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08',facecolor=c,edgecolor='none'));ax.text(x+w/2,y+h/2,t,ha='center',va='center',color='white',fontweight='bold',fontsize=10)
def arrow(x,y,X,Y):ax.annotate('',xy=(X,Y),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',color='#556575',lw=1.4))
for a0 in [(2.35,3.15,2.8,3.5),(2.35,3.15,2.8,2.2),(4.95,3.5,5.43,3.05),(4.95,2.2,5.43,2.7),(7.68,2.875,8.07,2.875),(9.87,2.875,10.2,2.875)]:arrow(*a0)
ax.text(6.58,1.25,r'$D=-\log(C_m^{-1/2}C_c C_m^{-1/2})$',ha='center',fontsize=11)
ax.text(9.98,.6,r'$\widehat C=C_m^{1/2}\exp(\widehat T)C_m^{1/2}$',ha='center',fontsize=11)
ax.text(.25,.28,'Offline: fine ANSYS operators train the residual. Online: fine solutions are not required.',fontsize=10,color='#34485a')
save(fig,1,'methodology','Workflow of the two-grid, discrepancy-normalized log-space correction.')
# 2: analytical schematic; not represented as solver graphic
fig,ax=plt.subplots(figsize=(9.1,3.1),layout='constrained');ax.set_aspect('equal');L=8.;cx=4.8;ry=.31;rx=.45;cy=.07
ax.add_patch(Rectangle((0,-.5),L,1,facecolor='#dce7ee',edgecolor='#274d68',lw=1.4));ax.add_patch(Ellipse((cx,cy),2*rx,2*ry,facecolor='white',edgecolor='#274d68',lw=1.4))
for k,c in enumerate([.25,.5,.75],1):
    x=c*L;ax.plot([x-.24,x+.24],[.51,.51],color=orange,lw=4);ax.annotate('',xy=(x,.53),xytext=(x,.9),arrowprops=dict(arrowstyle='-|>',color=orange,lw=1.8));ax.text(x,1.0,f'$F_{k}$',ha='center',color=orange,fontweight='bold')
for x in [0,L]:
    ax.plot([x-.12,x,x+.12,x-.12],[-.7,-.5,-.7,-.7],color=grey,lw=1.5)
ax.annotate(r'$r_y$',xy=(cx,cy+ry),xytext=(cx+.62,.22),arrowprops=dict(arrowstyle='->',color=grey));ax.annotate(r'$r_x$',xy=(cx+rx,cy),xytext=(cx+.7,-.30),arrowprops=dict(arrowstyle='->',color=grey))
ax.annotate('',xy=(0,-.94),xytext=(L,-.94),arrowprops=dict(arrowstyle='<->',color=grey));ax.text(L/2,-1.12,'Span $L$',ha='center')
ax.set(xlim=(-.3,8.3),ylim=(-1.25,1.25));ax.axis('off')
save(fig,2,'load_port_definition','Conceptual plane-stress web strip and three work-conjugate distributed load ports; schematic, not an ANSYS contour.')
# 3: design distributions
fig,axs=plt.subplots(1,2,figsize=(10.3,4),layout='constrained')
for s0,c in [('train',blue),('validation',grey),('test_ID',violet),('test_OOD',orange),('confirm_ID',green),('confirm_OOD',red)]:
    d=geometry[geometry.split==s0]
    axs[0].scatter(d.L,d.ry,s=17,alpha=.74,label=splitlabels[s0],color=c);axs[1].scatter(d.rx_over_ry,d.cy,s=17,alpha=.7,color=c)
axs[0].axhspan(.31,.32,color='#b1bac1',alpha=.2);axs[0].set(xlabel='Span (m)',ylabel='Vertical opening radius (m)',title='Sampling and extrapolation regimes');axs[1].set(xlabel='Opening aspect ratio',ylabel='Vertical eccentricity (m)',title='Opening geometry coverage');axs[0].legend(fontsize=7.5,ncol=2,loc='lower right')
save(fig,3,'dataset_coverage','Geometry-grouped development and independent confirmation design coverage.')
fig,ax=graph('Mesh hierarchy across all geometries','Mesh level','Number of elements')
vals=[df[df.level==l].nelems for l in lev];bp=ax.boxplot(vals,tick_labels=levlab,patch_artist=True,showfliers=False)
for i,b in enumerate(bp['boxes']):b.set_facecolor(colors[i]);b.set_alpha(.75)
ax.set_yscale('log');ax.tick_params(axis='x',rotation=15)
save(fig,4,'mesh_resolution_statistics','Element-count distribution for all five independently generated mesh levels.')
fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
for s,c in zip(splits,[blue,orange]):
    dd=conv[conv.split==s]
    for ax,col,y in [(axs[0],'energy_error','Relative worst-direction energy error (%)'),(axs[1],'frobenius_error','Relative matrix Frobenius error (%)')]:
        med=[100*dd[dd.level==l][col].median() for l in lev[:-1]]
        ax.plot(levlab[:-1],med,'o-',color=c,label=short[s])
        ax.set_yscale('log');ax.set_ylabel(y);ax.tick_params(axis='x',rotation=17)
axs[0].legend();axs[0].set_title('Independent extra-fine reference');axs[1].set_title('Matrix convergence')
save(fig,5,'mesh_convergence','Mesh refinement evaluated against 26 independent extra-fine confirmation references.')
fig,ax=graph('Error reduction over intermediate mesh','Intermediate FE energy error (%)','Proposed energy error (%)',(5.5,5.1))
for s,c in zip(splits,[blue,orange]):
    idx=idxs[s];ax.scatter(100*e('mid_FEM')[idx],100*e('PROPOSED')[idx],s=23,color=c,alpha=.8,label=short[s])
v=np.geomspace(.01,10,200);ax.plot(v,v,'--',color=grey,lw=1,label='Equal error');ax.plot(v,.1*v,':',color=green,lw=1,label='90% reduction')
ax.set(xscale='log',yscale='log',xlim=(.2,8),ylim=(.005,8));ax.legend(fontsize=8);note(ax,'Median reductions:\nID 90.7%; large openings 91.7%')
save(fig,6,'paired_error_reduction','Paired energy-error comparison on the 128 independent confirmation geometries.')
fig,axs=plt.subplots(1,2,figsize=(10.7,4.3),layout='constrained',sharey=True)
cdf_names=['mid_FEM','C_M__Richardson_log','C_M__global_log_scale','C_M__one_grid','PROPOSED']
for ax,s in zip(axs,splits):
    idx=idxs[s]
    for j,k in enumerate(cdf_names):
        z=np.sort(100*e(k)[idx]);ax.step(z,np.arange(1,len(z)+1)/len(z),where='post',lw=1.7,label=selected[k],color=colors[j],ls='-' if k=='PROPOSED' else '--' if j==2 else '-')
    ax.set(xscale='log',xlabel='Worst-direction energy error (%)',title=short[s]);ax.yaxis.set_major_formatter(PercentFormatter(1))
axs[0].set_ylabel('Empirical cumulative fraction');axs[1].legend(fontsize=8,loc='lower right')
save(fig,7,'error_cdf','Energy-error empirical cumulative distributions; fresh geometries only.')
fig,ax=graph('Transfer to larger openings','Vertical opening radius (m)','Energy-operator error (%)',(8.3,4.2))
for k,c,symb in [('mid_FEM',grey,'o'),('C_M__Richardson_log',orange,'^'),('PROPOSED',green,'o')]:
    ax.scatter(r,100*e(k),s=19,alpha=.72,label=selected[k],color=c,marker=symb)
ax.axvline(.31,color=grey,ls='--',lw=1);ax.axvspan(.32,.39,color=orange,alpha=.065);ax.set_yscale('log');ax.legend(fontsize=8);ax.text(.322,.013,'Beyond fitting radius',fontsize=8,color=orange)
save(fig,8,'error_vs_opening_radius','Geometry-dependent error and transfer beyond the fitting radius interval.')
fig,axs=plt.subplots(1,2,figsize=(11.5,5.2),layout='constrained',sharey=True)
for ax,s in zip(axs,splits):
    yy=np.arange(len(primary));x=np.array([100*np.median(e(k)[idxs[s]]) for k in primary]);p90=np.array([100*np.quantile(e(k)[idxs[s]],.9) for k in primary])
    for k,y,z,w in zip(primary,yy,x,p90):ax.plot([z,w],[y,y],color=green if k=='PROPOSED' else '#a6b5be',lw=2)
    ax.scatter(x,yy,c=[green if k=='PROPOSED' else blue for k in primary],s=43,label='Median',zorder=3);ax.scatter(p90,yy,marker='|',s=95,color=orange,label='90th percentile',zorder=3);ax.set(xscale='log',xlim=(.055,80),xlabel='Energy-operator error (%)',title=short[s])

axs[0].set_yticks(np.arange(len(primary)),[selected[k] for k in primary]);axs[0].invert_yaxis();axs[1].legend(fontsize=8)
save(fig,9,'baseline_comparison','Median and 90th-percentile energy errors for conventional and learned methods.')
fig,ax=graph('Bootstrap uncertainty of median error','Median energy error (%)','Method and test regime',(8,5.3))
names=['mid_FEM','C_M__Richardson_log','C_M__global_log_scale','C_M__two_grid_raw','PROPOSED']
for j,s in enumerate(splits):
    for k,name in enumerate(names):
        b=boot[(boot.model==name)&(boot.split==s)].iloc[0];y=k*2.4+j*.85
        ax.errorbar(100*b['median'],y,xerr=[[100*(b['median']-b.CI_low)],[100*(b.CI_high-b['median'])]],fmt='o',capsize=3,color=[blue,orange][j],label=short[s] if k==0 else None)
ax.set_yticks(np.arange(len(names))*2.4+.425,[selected[k] for k in names]);ax.set_xscale('log');ax.invert_yaxis();ax.legend()
save(fig,10,'bootstrap_intervals','Geometry-resampled 95% bootstrap confidence intervals for median energy errors.')
fig,ax=graph('Incremental value of the learned correction','Paired median improvement (percentage points)','Baseline compared with proposed',(7.8,4.8))
for j,s in enumerate(splits):
    b=paired[paired.split==s]
    for k,base in enumerate(['mid_FEM','C_M__Richardson_log','C_M__global_log_scale','C_M__two_grid_raw','C_M__one_grid']):
        row=b[b.baseline==base].iloc[0];y=k*2.4+j*.85;x=row.median_paired_improvement_pp
        ax.errorbar(x,y,xerr=[[max(0,x-row.ci_low_pp)],[max(0,row.ci_high_pp-x)]],fmt='o',capsize=3,color=[blue,orange][j],label=short[s] if k==0 else None)
ax.axvline(0,color=grey,ls='--');ax.set_yticks(np.arange(5)*2.4+.425,[selected[k] for k in ['mid_FEM','C_M__Richardson_log','C_M__global_log_scale','C_M__two_grid_raw','C_M__one_grid']]);ax.invert_yaxis();ax.legend(fontsize=9)
save(fig,11,'paired_bootstrap','Paired improvement intervals; intervals crossing zero do not establish superiority.')
fig,axs=plt.subplots(1,2,figsize=(10.2,4),layout='constrained')
for ax,s in zip(axs,splits):
    idx=idxs[s];models=['mid_FEM','C_M__global_log_scale','C_M__one_grid','C_M__two_grid_raw','PROPOSED']
    vals=[100*e(k)[idx] for k in models];b=ax.boxplot(vals,patch_artist=True,tick_labels=['Anchor','Global','One-grid','Raw two-grid','Log two-grid'],showfliers=True)
    for j,box in enumerate(b['boxes']):box.set_facecolor(green if j==4 else blue);box.set_alpha(.7)
    ax.set(yscale='log',title=short[s],ylabel='Energy error (%)');ax.tick_params(axis='x',rotation=22,labelsize=8)
save(fig,12,'ablation','Ablation against global scaling, one-grid ML, and additive two-grid ML.')
fig,ax=graph('Guaranteeing positive strain energy','Opening radius (m)','Smallest compliance eigenvalue (nm/N)')
for s,c in zip(splits,[blue,orange]):
    idx=idxs[s];ax.scatter(r[idx],np.linalg.eigvalsh(P[idx])[:,0],s=24,alpha=.8,label=short[s],color=c)
ax.axhline(0,color=red,ls='--');ax.legend();note(ax,'128 / 128 SPD\n0 non-finite operators')
save(fig,13,'positive_energy','Minimum eigenvalue of each predicted compliance operator.')
fig,ax=graph('Random signed loading: directional energy bound','Exact worst-direction energy error (%)','Maximum sampled directional error (%)',(5.6,5.2))
l=loads[loads.model=='PROPOSED'].set_index('id').loc[ids];z=100*l.maximum_sample_energy.to_numpy();x=100*e('PROPOSED')
for s,c in zip(splits,[blue,orange]):
    idx=idxs[s];ax.scatter(x[idx],z[idx],s=22,alpha=.8,color=c,label=short[s])
lim=[max(.005,min(x.min(),z.min())*.7),max(x.max(),z.max())*1.3];ax.plot(lim,lim,'--',color=grey,label='Exact operator bound');ax.set(xscale='log',yscale='log',xlim=lim,ylim=lim);ax.legend(fontsize=8)
save(fig,14,'energy_bound','Worst-case operator error bounds the sampled energy errors for signed load vectors.')
fig,ax=graph('Independent mixed-load validation','Direct ANSYS port displacement (mm)','Predicted port displacement (mm)',(5.5,5))
for s,c in zip(splits,[blue,orange]):
    d=mixed[mixed.split==s];u=d[[f'ansys_u{i}_mm' for i in range(1,4)]].to_numpy().ravel();v=d[[f'ml_u{i}_mm' for i in range(1,4)]].to_numpy().ravel();ax.scatter(u,v,s=27,alpha=.8,color=c,label=short[s])
u=mixed[[f'ansys_u{i}_mm' for i in range(1,4)]].to_numpy();lim=[u.min()*1.1,u.max()*1.1];ax.plot(lim,lim,'--',color=grey,lw=1);ax.set(xlim=lim,ylim=lim);ax.set_aspect('equal',adjustable='box');ax.legend(fontsize=8);note(ax,'24 independently solved load cases\n72 port responses')
save(fig,15,'mixed_load_parity','Prediction versus direct ANSYS solution for independent mixed-load cases.')
fig,ax=graph('Independent numerical checks','Mixed-load case index','Relative error',(8,4))
k=np.arange(1,len(mixed)+1);ax.semilogy(k,mixed.superposition_error,'o-',ms=3,color=blue,label='Basis superposition');ax.semilogy(k,mixed.equilibrium_error,'s-',ms=3,color=orange,label='Vertical force equilibrium');ax.axhline(1e-6,color=grey,ls='--',label='Verification tolerance');ax.set_xticks([1,4,8,12,16,20,24]);ax.legend(fontsize=8)
save(fig,16,'independent_fem_verification','Numerical equilibrium and superposition checks for 24 independent ANSYS runs.')
fig,axs=plt.subplots(1,3,figsize=(10.5,3.6),layout='constrained')
idx=pidx['confirm_OOD_000'];vmin=min(Y[idx].min(),P[idx].min());vmax=max(Y[idx].max(),P[idx].max())
for ax,z,t in [(axs[0],Y[idx],'Fine FE'),(axs[1],P[idx],'Proposed'),(axs[2],100*(P[idx]-Y[idx])/Y[idx],'Entry error (%)')]:
    im=ax.imshow(z,cmap='coolwarm' if ax is axs[2] else 'Blues',vmin=None if ax is axs[2] else vmin,vmax=None if ax is axs[2] else vmax)
    for i in range(3):
        for j in range(3):ax.text(j,i,f'{z[i,j]:.3f}' if ax is axs[2] else f'{z[i,j]:.2f}',ha='center',va='center',fontsize=9,color='black')
    ax.set_xticks(range(3),['1','2','3']);ax.set_yticks(range(3),['1','2','3']);ax.set_title(t);ax.grid(False)
fig.suptitle('Representative large-opening compliance operator (nm/N)')
save(fig,17,'operator_matrix_example','Fine and learned compliance operator for fixed confirmation geometry OOD_000.')
fig,ax=graph('Displacement accuracy across signed loading','Test regime','Median relative displacement error (%)')
models=['mid_FEM','C_M__Richardson_log','C_M__global_log_scale','C_M__one_grid','C_M__two_grid_raw','PROPOSED'];x=np.arange(2);w=.12
for j,k in enumerate(models):
    yy=[100*loads[(loads.model==k)&(loads.split==s)].median_displacement.median() for s in splits]
    ax.bar(x+(j-2.5)*w,yy,width=w,label=selected[k],color=colors[j])
ax.set_xticks(x,[short[s] for s in splits]);ax.set_yscale('log');ax.legend(fontsize=7.5,ncol=2)
save(fig,18,'signed_load_displacement','Per-geometry median displacement errors across 256 normalized signed load vectors.')
fig,ax=graph('Accuracy against extra-fine reference','Confirmation regime','Median worst-direction energy error (%)')
x=np.arange(2);w=.22
for j,(l0,lab,c) in enumerate([('mid','Intermediate',grey),('fine','Fine reference',blue),('proposed','Proposed',green)]):
    vals=[100*conv[(conv.split==s)&(conv.level==l0)].energy_error.median() for s in splits];ax.bar(x+(j-1)*w,vals,w,label=lab,color=c)
ax.set_xticks(x,[short[s] for s in splits]);ax.legend(fontsize=9)
save(fig,19,'extra_fine_reference_accuracy','Comparison to extra-fine meshes; quantifies the remaining discretization error.')
fig,ax=graph('Measured computational cost','Matched 64-geometry workflow','Wall time per geometry (s)',(7.3,4))
names={'fine_only':'Fine FE','coarse_plus_mid':'C+M + ML','vcoarse_plus_coarse':'VC+C + ML'}
x=np.arange(len(timing));v=timing.total_wall_s_per_geometry.to_numpy();ax.bar(x,v,color=[grey,blue,green][:len(x)],width=.56)
ax.set_xticks(x,[names.get(k,k) for k in timing.workflow]);ax.set_ylim(0,max(v)*1.24)
for i,z in enumerate(v):ax.text(i,z+max(v)*.025,f'{z:.3f} s',ha='center',fontsize=9)
save(fig,20,'measured_computational_cost','End-to-end batch timing with the same eight two-thread workers, plus measured inference.')
fig,ax=graph('Cost–accuracy trade-off','Wall time per geometry (s)','Large-opening median energy error (%)',(6.9,4.4))
for name,key,c in [('coarse_plus_mid','PROPOSED',blue),('vcoarse_plus_coarse','VC_C__normalized_residual',green)]:
    if name not in set(timing.workflow):continue
    t=timing[timing.workflow==name].iloc[0].total_wall_s_per_geometry;v=100*np.median(e(key)[idxs['confirm_OOD']]);ax.scatter(t,v,s=85,color=c,label=names[name]);ax.annotate(f'{v:.3f}%',(t,v),xytext=(6,6),textcoords='offset points')
t=timing[timing.workflow=='fine_only'].iloc[0].total_wall_s_per_geometry;ax.scatter(t,0,s=75,color=grey,label='Fine FE reference');ax.legend(fontsize=8);ax.set_ylim(bottom=-.035)
save(fig,21,'cost_accuracy_tradeoff','Measured computational cost and large-opening error relative to fine FE.')
fig,ax=graph('First candidate: failed geometry-only transfer','Test regime','Median energy-operator error (%)')
nms=['analytical','direct_raw','additive_analytical','proposed_log_SPD'];x=np.arange(2);w=.18
for j,nm in enumerate(nms):
    y=[100*screen[(screen.model==nm)&(screen.split==s)].median_energy.iloc[0] for s in ['test_ID','test_OOD']]
    ax.bar(x+(j-1.5)*w,y,w,label={'analytical':'Analytical','direct_raw':'Direct ML','additive_analytical':'Additive ML','proposed_log_SPD':'Candidate 1'}[nm],color=colors[j])
ax.axhline(10,color=red,ls='--',label='OOD acceptance limit');ax.set_xticks(x,['Original ID','Original large openings']);ax.legend(fontsize=8,ncol=2)
save(fig,22,'candidate1_screening','Transparent screening outcome for the rejected geometry-only research candidate.')
fig,ax=graph('Mesh reciprocity and positive energy checks','Smallest eigenvalue (nm/N)','Relative reciprocity residual')
for l,c in zip(lev,colors):
    d=df[df.level==l];ax.scatter(d.min_eigen,np.maximum(d.reciprocity,1e-18),s=8,alpha=.45,label=l,color=c)
ax.set_yscale('log');ax.legend(fontsize=8,ncol=2)
save(fig,23,'fem_physical_consistency','Raw finite-element reciprocity residuals and minimum compliance eigenvalues across all retained meshes.')
pd.DataFrame(manifest).to_csv(figdir/'figure_index.csv',index=False)
# Compact manuscript-ready tables in LaTeX.
def latex(path,caption,label,header,rows,fmt):
    body=['\\begin{table}[htbp]','\\centering','\\caption{'+caption+'}','\\label{'+label+'}','\\begin{tabular}{'+fmt+'}','\\hline',' & '.join(header)+r' \\','\\hline']
    for row in rows:body.append(' & '.join(map(str,row))+r' \\')
    body+=['\\hline','\\end{tabular}','\\end{table}']
    (tab/path).write_text('\n'.join(body)+'\n',encoding='utf-8')
trows=[]
for nm in primary:
    a0=performance[(performance.model==nm)&(performance.split==splits[0])].iloc[0];b0=performance[(performance.model==nm)&(performance.split==splits[1])].iloc[0]
    trows.append([selected[nm],f'{100*a0.median_energy:.3f}',f'{100*a0.p90_energy:.3f}',f'{100*b0.median_energy:.3f}',f'{100*b0.p90_energy:.3f}'])
latex('table_main_accuracy.tex','Relative energy-operator errors (\\%) on 128 independent confirmation geometries.','tab:accuracy',['Method','ID median','ID P90','Large-opening median','Large-opening P90'],trows,'lrrrr')
trows=[]
for l in lev:
    d=df[df.level==l];trows.append([l,len(d),f'{d.nelems.min():d}',f'{d.nelems.median():.0f}',f'{d.nelems.max():d}',f'{d.reciprocity.max():.2e}'])
latex('table_mesh_dataset.tex','Mesh hierarchy and reciprocity checks for the retained finite-element dataset.','tab:mesh',['Level','Models','Min. elements','Median','Max.','Max. reciprocity'],trows,'lrrrrr')
trows=[]
for s in splits:
    for l in ['mid','fine','proposed']:
        d=conv[(conv.split==s)&(conv.level==l)];trows.append([short[s],l,len(d),f'{100*d.energy_error.median():.3f}',f'{100*d.energy_error.max():.3f}',f'{100*d.frobenius_error.median():.3f}'])
latex('table_extra_fine.tex','Comparison with independent extra-fine reference operators; errors in \\%.','tab:extra',['Regime','Method','n','Median energy','Max. energy','Median Frobenius'],trows,'llrrrr')
latex('table_mixed_load.tex','Independent mixed-load verification.','tab:mixed',['Quantity','Value'],[['Independent combinations',len(mixed)],['Max. superposition error',f'{mixed.superposition_error.max():.3e}'],['Max. equilibrium error',f'{mixed.equilibrium_error.max():.3e}'],['Median ML displacement error (\\%)',f'{100*mixed.ml_displacement_error.median():.3f}'],['Max. ML displacement error (\\%)',f'{100*mixed.ml_displacement_error.max():.3f}']],'lr')
latex('table_cost.tex','Matched-workload timing, including the two FE inputs where required.','tab:cost',['Workflow','Geometries','Total FE time (s)','Wall s/geometry'],[[names.get(z.workflow,z.workflow),z.geometries,f'{z.elapsed_s:.3f}',f'{z.total_wall_s_per_geometry:.4f}'] for _,z in timing.iterrows()],'lrrr')
native=root/'ANSYS_Native_Figures'
if (out/'ANSYS_Native_Figures').exists():shutil.rmtree(out/'ANSYS_Native_Figures')
shutil.copytree(native,out/'ANSYS_Native_Figures')
# Index native source figures, publication charts and actual ANSYS solver provenance.
nativeindex=pd.read_csv(native/'native_plot_index.csv')
summary=dict(geometries=int(geometry.id.nunique()),geometry_mesh_records=len(df),basis_load_cases=len(basis),fine_models=int((df.level=='fine').sum()),extra_fine_models=int((df.level=='extra').sum()),max_reciprocity=float(df.reciprocity.max()),min_eigen=float(df.min_eigen.min()),minimum_gauss_jacobian=float(df.minjac.min()),max_independent_superposition_error=float(mixed.superposition_error.max()),max_independent_equilibrium_error=float(mixed.equilibrium_error.max()),mixed_ml_median_error=float(mixed.ml_displacement_error.median()),mixed_ml_max_error=float(mixed.ml_displacement_error.max()),native_count=len(nativeindex),scientific_count=len(manifest),inference_s_per_geometry=inf,gate=json.loads((ml/'gate_results.json').read_text()))
(out/'study_summary.json').write_text(json.dumps(summary,indent=2))
# Gallery is local HTML only. All images remain original.
parts=['<!doctype html><meta charset="utf-8"><title>FEM–ML research figure gallery</title><style>body{font:16px Arial,sans-serif;margin:28px;background:#f4f6f8;color:#213745}section{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:12px}figure{background:white;padding:10px;border:1px solid #d9e0e5;margin:0}img{width:100%;height:auto}figcaption{padding:6px}</style>',f'<h1>Energy-consistent multi-fidelity FEM–ML research</h1><p>{len(manifest)} scientific figures and {len(nativeindex)} native ANSYS PNGs.</p><h2>Scientific figures</h2><section>']
for z in manifest:
    file='Figures/'+z['filename']+'.png';parts.append(f'<figure><a href="{file}"><img loading="lazy" src="{file}"></a><figcaption>{html.escape(z["caption"])}</figcaption></figure>')
parts.append('</section><h2>Native ANSYS figures</h2><section>')
for _,z in nativeindex.iterrows():
    file='ANSYS_Native_Figures/'+z.file;parts.append(f'<figure><a href="{file}"><img loading="lazy" src="{file}"></a><figcaption>{html.escape(z.design+" | "+z["plot"])}</figcaption></figure>')
parts.append('</section>');(out/'Open_Figure_Gallery.html').write_text('\n'.join(parts),encoding='utf-8')
print('SUMMARY',summary,flush=True)
print('CONVERGENCE',convsum[convsum.split.isin(splits)&convsum.level.isin(['fine','proposed','mid'])].to_string(index=False),flush=True)
print('PAIRED',paired.to_string(index=False),flush=True)
print('TIMING',timing.to_string(index=False),flush=True)
