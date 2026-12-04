"""Plot fixed development-mesh checks, never final-test or continuum errors."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
from scipy.linalg import eigvalsh, solve_triangular
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'development_operators.json'
data=json.loads(SOURCE.read_text())
PIDS=['dec04_selection_000','dec04_selection_016','dec04_selection_032','dec04_selection_048']
SIDS=['shell_selection_0018','shell_selection_0044','shell_selection_0048','shell_selection_0060']
PH={'coarse':.22,'mid':.15,'fine':.105,'extra':.0525,'refined_reference':.02625}
SH={'coarse':.16,'mid':.08,'fine':.04,'extra':.02}
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7']

def energy(c,r):
    c=np.asarray(c);r=np.asarray(r)
    assert c.shape==r.shape and np.allclose(c,c.T,rtol=0,atol=1e-10)
    np.linalg.cholesky(c);chol=np.linalg.cholesky(r)
    answer=float(np.max(np.abs(eigvalsh(c,r)-1)))
    left=solve_triangular(chol,c-r,lower=True)
    white=solve_triangular(chol,left.T,lower=True).T
    check=float(np.max(np.abs(np.linalg.eigvalsh((white+white.T)/2))))
    assert abs(answer-check)<2e-12
    return answer

def index(records):
    d={(r['id'],r['level']):r for r in records}
    assert len(d)==len(records)
    return d

plane=index(data['plane']['records']);shell=index(data['shell']['records']);extra=index(data['shell_finer']['records'])
assert len(plane)==20 and len(shell)==28 and len(extra)==12
repeat_checks=[]
for gid in SIDS:
    for old,new in [('mid','quadratic_mid'),('fine','quadratic_reference')]:
        a=extra[gid,old];b=shell[gid,new]
        assert a['input_sha256']==b['input_sha256'] and a['nnodes']==b['nnodes'] and a['nelems']==b['nelems']
        difference=energy(a['C'],b['C'])
        repeat_checks.append(dict(id=gid,level=old,relative_energy_repeat_difference=difference,input_sha256=a['input_sha256']))
        assert difference<1e-9 # Independent same-input solves need not be bit-identical.

rows=[];mesh=[]
for group,ids,levels in [('plane_Q4',PIDS,list(PH)),('shell_Q4',SIDS,list(SH)),('shell_Q8',SIDS,list(SH))]:
    for j,gid in enumerate(ids):
        ref=plane[gid,'refined_reference'] if group=='plane_Q4' else extra[gid,'extra']
        for level in levels:
            if group=='plane_Q4':record=plane[gid,level];h=PH[level]
            elif group=='shell_Q4':record=shell[gid,level];h=SH[level]
            else:
                record=extra[gid,'extra'] if level=='extra' else shell[gid,{'coarse':'quadratic_coarse','mid':'quadratic_mid','fine':'quadratic_reference'}[level]]
                h=SH[level]
            mesh.append(dict(group=group,case=gid,level=level,h=h,nodes=record['nnodes'],elements=record['nelems'],total_nodal_dofs=(2 if group=='plane_Q4' else 6)*record['nnodes']))
            isref=(group=='plane_Q4' and level=='refined_reference') or (group=='shell_Q8' and level=='extra')
            if not isref:
                value=100*energy(record['C'],ref['C'])
                assert np.isfinite(value) and value>0
                rows.append(dict(group=group,case=gid,label=('P' if group=='plane_Q4' else 'S')+str(j+1),level=level,h=h,energy_error_pct=value))
for name,table in [('convergence_errors.csv',rows),('mesh_sizes.csv',mesh)]:
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(7.1,3.7),layout='constrained')
for ax,group,title,ids in zip(axes,['plane_Q4','shell_Q8'],['(a) Plane-stress web','(b) I-section shell'],[PIDS,SIDS]):
    for k,gid in enumerate(ids):
        rr=[r for r in rows if r['group']==group and r['case']==gid]
        ax.plot([r['h'] for r in rr],[r['energy_error_pct'] for r in rr],'-o',color=COLORS[k],lw=1.6,ms=4,label=rr[0]['label'])
        if group=='shell_Q8':
            q4=[r for r in rows if r['group']=='shell_Q4' and r['case']==gid]
            ax.plot([r['h'] for r in q4],[r['energy_error_pct'] for r in q4],'--s',color=COLORS[k],lw=1.35,ms=3.5,mfc='white')
    ax.set(xscale='log',yscale='log',title=title,xlabel='Nominal corner-mesh size, h (m)')
    ticks=[.22,.15,.105,.0525] if group=='plane_Q4' else [.16,.08,.04,.02]
    ax.set_xticks(ticks,[str(v) for v in ticks]);ax.invert_xaxis();ax.minorticks_off()
    ax.grid(which='major',color='#DDDDDD',lw=.6);legend=ax.legend(ncol=2,frameon=False,fontsize=8,loc='upper right')
    ax.set_ylabel('Worst-direction energy error (%)')
    ax.text(.02,.02,'Reference: Q4, h = 0.02625 m' if group=='plane_Q4' else 'Reference: Q8, h = 0.02 m',transform=ax.transAxes,fontsize=8,va='bottom',bbox={'facecolor':'white','edgecolor':'none','alpha':.9})
    if group=='shell_Q8':
        ax.add_artist(legend)
        ax.legend(handles=[Line2D([0],[0],color='#333333',ls='--',marker='s',mfc='white',label='Q4'),Line2D([0],[0],color='#333333',marker='o',label='Q8')],frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(0,.08),fontsize=8)
for ext in ('pdf','svg','png'):fig.savefig(ROOT/('fig_development_mesh_convergence.'+ext),dpi=600)
plt.close(fig)

stats=[]
for group,levels in [('plane_Q4',list(PH)),('shell_Q4',list(SH)),('shell_Q8',list(SH))]:
    for level in levels:
        rr=[r for r in mesh if r['group']==group and r['level']==level]
        stats.append(dict(group=group,level=level,h=rr[0]['h'],nodes_min=min(r['nodes'] for r in rr),nodes_max=max(r['nodes'] for r in rr),elements_min=min(r['elements'] for r in rr),elements_max=max(r['elements'] for r in rr)))
shell_fine=[r for r in rows if r['group']=='shell_Q8' and r['level']=='fine']
report=dict(status='passed_fixed_development_mesh_check',source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),original_aggregate_sha256={k:v['source_sha256'] for k,v in data.items()},plane_ids=PIDS,shell_ids=SIDS,operator_rows=len(mesh),error_rows=len(rows),mesh_ranges=stats,q8_fine_to_extra_pct={r['case']:r['energy_error_pct'] for r in shell_fine},independent_eigenvalue_and_cholesky_checks=True,overlapping_audit_and_development_repeat_checks=repeat_checks,repeat_difference_limit=1e-9,repeat_scope='Separate same-input solver runs; observed numerical differences are reported rather than described as byte-identical operators.',test_labels_used=False,scope='Four fixed selection geometries per family. Both reference operators retain discretization error; no continuum convergence order or population guarantee is inferred.')
(ROOT/'convergence_validation.json').write_text(json.dumps(report,indent=2)+'\n')
table=[]
for r in stats:
    label={'plane_Q4':'Plane Q4','shell_Q4':'Shell Q4','shell_Q8':'Shell Q8'}[r['group']]
    table.append(f"{label} & {r['h']:g} & {r['nodes_min']:,}--{r['nodes_max']:,} & {r['elements_min']:,}--{r['elements_max']:,} \\\\")
text=r'''\subsection{Development mesh checks}
\label{sec:development_mesh_checks}
Figure~\ref{fig:development_mesh_convergence} compares successive meshes on four fixed selection geometries from each benchmark. Each curve uses the same geometry and load functions at every resolution. The plane comparison uses the refined Q4 reference, while both shell formulations use the finer Q8 operator. These are numerical-reference comparisons; the figure does not assign an asymptotic convergence order or identify either reference with the exact solution. Table~\ref{tab:development_mesh_sizes} gives the corresponding mesh sizes. The quadratic shell uses more nodes at a given corner-mesh size because adjacent elements share midside nodes.

\begin{figure}[tb]
\centering\includegraphics[width=\linewidth]{fig_development_mesh_convergence.pdf}
\caption{Mesh-resolution checks on fixed development geometries. Plane cases P1--P4 correspond to selection indices 0, 16, 32 and 48; shell cases S1--S4 correspond to indices 18, 44, 48 and 60. In the shell panel, dashed Q4 and solid Q8 curves use identical cases and the same Q8 reference at $h=0.02$~m. Smaller $h$ lies to the right. Reference meshes themselves are omitted from the error curves. The panels use separate vertical scales and measure discretization differences for the retained load spaces, rather than stress convergence.}
\label{fig:development_mesh_convergence}
\end{figure}

\begin{table}[tb]
\centering\small
\caption{Node and element counts across the four fixed selection geometries in each mesh-resolution check. Ranges describe these cases only. Plane nodes carry two displacement degrees of freedom; shell nodes carry three translations and three rotations before support constraints.}
\label{tab:development_mesh_sizes}
\begin{tabular}{@{}lrrr@{}}\toprule
Formulation & $h$ (m) & Nodes & Elements\\\midrule
'''+ '\n'.join(table)+r'''
\bottomrule\end{tabular}
\end{table}
'''
(ROOT/'development_mesh_results.tex').write_text(text)
print(json.dumps({k:report[k] for k in ('status','operator_rows','error_rows','q8_fine_to_extra_pct')}))
