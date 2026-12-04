"""Recompute matched timing statistics from immutable completed job records."""
from pathlib import Path
import csv,json,hashlib,math,statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'completed_timing_received/complete_timing_20261204_v8'
OUT=ROOT/'manuscript_assembly_v5'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(j):return j['mode'],j['repetition'],tuple(j['geometry_ids'])
data=[]
for family,count in [('plane',120),('shell',165)]:
    p=read(SRC/family/'benchmark_plan.json');s=read(SRC/family/'summary.json')
    assert s['status']=='complete' and len(s['jobs'])==len(p['jobs'])==count
    assert s['plan_sha256']==sha(SRC/family/'benchmark_plan.json')
    jobs={j['index']:j for j in p['jobs']}
    refs={key(j):j['fem_workflow_wall_seconds'] for j in s['jobs'] if j['workflow']=='referenceonly'}
    assert len(refs)==15
    for j in s['jobs']:
        assert j['status']=='complete' and not j['failures'] and j['requested_records']==j['successful_records']
        assert all(j[k]==jobs[j['index']][k] for k in ['workflow','geometry_ids','repetition','mode','acquisition'])
        methods=[(j['workflow'],'FEM acquisition',0.)]+[(name,'ML acquisition + inference',v['complete_inference_wall_seconds']) for name,v in j['inference'].items() if name!='frozen_primary_policy']
        for name,kind,inference in methods:
            t=j['fem_workflow_wall_seconds']+inference
            data.append(dict(family=family,method=name,kind=kind,mode=j['mode'],tolerance='',reference=refs[key(j)],acquisition=j['fem_workflow_wall_seconds'],inference=inference,completion=0.,total=t,ratio=refs[key(j)]/t))
policy=read(SRC/'shell_policy_completion/summary.json')
assert policy['status']=='complete' and len(policy['tasks'])==60
assert policy['plan_sha256']==sha(SRC/'shell_policy_completion/benchmark_plan.json')
for r in policy['tasks']:
    assert r['status']=='complete' and r['fallback_count']==0
    t=sum(r[k] for k in ['input_workflow_wall_seconds','policy_inference_wall_seconds','policy_completion_wall_seconds'])
    assert math.isclose(t,r['complete_composed_policy_wall_seconds'],rel_tol=1e-12)
    data.append(dict(family='shell',method='frozen_primary_policy',kind='Measured sequential policy components',mode=r['mode'],tolerance=r['tolerance'],reference=r['direct_reference_wall_seconds'],acquisition=r['input_workflow_wall_seconds'],inference=r['policy_inference_wall_seconds'],completion=r['policy_completion_wall_seconds'],total=t,ratio=r['direct_reference_wall_seconds']/t))
assert len(data)==915
groups={}
for r in data:groups.setdefault(tuple(r[k] for k in ['family','method','kind','mode','tolerance']),[]).append(r)
archived=list(csv.DictReader((SRC/'final_timing_analysis_v1/timing_summary_all_methods.csv').open()))
assert len(groups)==len(archived)==122
rows={}
for r in archived:
    k=tuple(r[x] for x in ['family','method','kind','mode'])+(float(r['tolerance']) if r['tolerance'] else '',)
    g=groups[k];assert len(g)==int(r['n'])==(3 if r['mode']=='batch' else 12)
    for old,new in [('median_reference_s','reference'),('median_acquisition_s','acquisition'),('median_inference_s','inference'),('median_completion_s','completion'),('median_total_s','total'),('median_paired_speed_ratio','ratio')]:
        assert math.isclose(float(r[old]),st.median(x[new] for x in g),rel_tol=2e-12),old
    assert math.isclose(float(r['min_paired_speed_ratio']),min(x['ratio'] for x in g),rel_tol=2e-12)
    assert math.isclose(float(r['max_paired_speed_ratio']),max(x['ratio'] for x in g),rel_tol=2e-12)
    rows[k]=r

def get(fam,method,mode,kind='ML acquisition + inference',tol=''):
    return rows[(fam,method,kind,mode,tol)]
choices=[('plane','referenceonly','Fine reference','FEM acquisition'),('plane','q8_midonly','Intermediate Q8','FEM acquisition'),('plane','global_scalar','Global scalar','ML acquisition + inference'),('plane','gram','Gram correction','ML acquisition + inference'),('plane','full_packed','Full packed log','ML acquisition + inference'),('plane','three_mesh','Three-mesh correction','ML acquisition + inference'),('shell','referenceonly','Fine reference','FEM acquisition'),('shell','q8_midonly','Intermediate Q8','FEM acquisition'),('shell','quadratic_coarse_mid__global_scalar','Global scalar','ML acquisition + inference'),('shell','quadratic_coarse_mid__equivariant_quadratic','Spectral correction','ML acquisition + inference'),('shell','quadratic_coarse_mid__gram_equivariant','Gram correction','ML acquisition + inference'),('shell','quadratic_coarse_mid__packed_full_log_krr','Full packed log','ML acquisition + inference'),('shell','quadratic_coarse_mid__pinti_published','Graph: published preset','ML acquisition + inference'),('shell','quadratic_coarse_mid__pinti_tuned','Graph: tuned','ML acquisition + inference')]
lines=[r'\begin{table}[tb]',r'\centering\scriptsize',r'\caption{Complete online wall times and matched reference-to-method time ratios. Batch times cover 16 geometries and three repetitions; isolated-query times pool four prescribed geometries, each repeated three times. Times and ratios are separate medians. Brackets give the observed ratio range, not a confidence interval. Prediction costs include fresh-process startup and model loading.}',r'\label{tab:complete_timing}',r'\begin{tabular}{@{}llrrrr@{}}',r'\toprule',r'& & \multicolumn{2}{c}{16-geometry batch} & \multicolumn{2}{c}{Isolated query}\\',r'Benchmark & Method & Time (s) & Ratio [range] & Time (s) & Ratio [range]\\',r'\midrule']
for fam,name,label,kind in choices:
    b=get(fam,name,'batch',kind);s=get(fam,name,'single',kind)
    def ratio(r):return f"{float(r['median_paired_speed_ratio']):.2f} [{float(r['min_paired_speed_ratio']):.2f}, {float(r['max_paired_speed_ratio']):.2f}]"
    lines.append(('Plane' if fam=='plane' else 'Shell')+' & '+label+f" & {float(b['median_total_s']):.2f} & {ratio(b)} & {float(s['median_total_s']):.2f} & {ratio(s)}"+r'\\')
lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
(OUT/'table_complete_timing.tex').write_text('\n'.join(lines)+'\n')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(7.1,5.6),gridspec_kw={'width_ratios':[1.1,1]})
for row,fam in enumerate(['plane','shell']):
    chosen=[x for x in choices if x[0]==fam and (fam=='plane' or x[2] not in ['Global scalar','Spectral correction'])]
    labels=[x[2] for x in chosen];y=np.arange(len(chosen))
    for mi,(mode,col) in enumerate([('batch','#176B87'),('single','#CB653D')]):
        rr=[get(fam,x[1],mode,x[3]) for x in chosen]
        med=np.array([float(x['median_paired_speed_ratio']) for x in rr]);lo=np.array([float(x['min_paired_speed_ratio']) for x in rr]);hi=np.array([float(x['max_paired_speed_ratio']) for x in rr])
        axs[row,1].errorbar(med,y+(mi-.5)*.24,xerr=[med-lo,hi-med],fmt='o',ms=3.3,color=col,capsize=2,lw=.9,label='Batch' if mode=='batch' else 'Isolated')
    b=[get(fam,x[1],'batch',x[3]) for x in chosen]
    acq=np.array([float(x['median_acquisition_s']) for x in b]);inf=np.array([float(x['median_inference_s']) for x in b])
    axs[row,0].barh(y,acq,color='#176B87',height=.56,label='FE acquisition')
    axs[row,0].barh(y,inf,left=acq,color='#D9A441',height=.56,label='Prediction')
    axs[row,0].set_yticks(y,labels);axs[row,1].set_yticks(y,[])
    for ax in axs[row]:ax.invert_yaxis();ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
    axs[row,0].set_xlabel('Median component wall time (s)')
    axs[row,1].set_xlabel('Matched reference / complete method time')
    axs[row,1].axvline(1,color='.4',ls='--',lw=.8)
    axs[row,0].set_title(('(a) Plane' if row==0 else '(c) Shell')+': 16-geometry batch',loc='left',fontsize=9)
    axs[row,1].set_title('(b) Plane: paired time ratios' if row==0 else '(d) Shell: paired time ratios',loc='left',fontsize=9)
axs[0,0].legend(frameon=False,fontsize=7,loc='lower right');axs[0,1].legend(frameon=False,fontsize=7,loc='lower right')
fig.tight_layout(w_pad=2,h_pad=2)
fig.savefig(OUT/'figure_complete_timing.pdf',bbox_inches='tight');fig.savefig(OUT/'figure_complete_timing.png',dpi=450,bbox_inches='tight');plt.close(fig)
(OUT/'figure_complete_timing.tex').write_text(r'''\begin{figure}[tb]
\centering
\includegraphics[width=\linewidth]{figure_complete_timing.pdf}
\caption{Measured computational cost. Panels (a,c) show separate median FE-acquisition and prediction components; their sum need not equal the median complete time. Panels (b,d) show median matched reference-to-method ratios and their observed ranges. A ratio above one indicates a shorter measured time than the stated numerical-reference workflow. All repetitions, including those with retained performance warnings, enter the comparison.}
\label{fig:complete_timing}
\end{figure}
''')
report=dict(status='passed',paired_rows_recomputed=len(data),summary_rows_recomputed=len(rows),all_reported_summary_values_match=True,warning_affected_jobs=sorted({x['job'] for x in read(SRC/'shell_timing_performance_warning_review_v1.json')['records']}),evidence_sha256={str(p.relative_to(SRC)):sha(p) for p in [SRC/'plane/summary.json',SRC/'plane/benchmark_plan.json',SRC/'shell/summary.json',SRC/'shell/benchmark_plan.json',SRC/'shell_policy_completion/summary.json',SRC/'shell_policy_completion/benchmark_plan.json',SRC/'final_timing_analysis_v1/timing_summary_all_methods.csv']})
(ROOT/'completed_timing_received/independent_timing_statistics_review.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='evidence_sha256'}))
