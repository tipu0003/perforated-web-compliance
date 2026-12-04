"""Original, source-checked geometry and method schematics (not FE fields)."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Ellipse,Polygon,FancyArrowPatch,FancyBboxPatch

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'original_method_figures'
OUT.mkdir(exist_ok=True)
W=180/25.4
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.linewidth':.7,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans'})
BLUE='#14749B';ORANGE='#D05F24';PURPLE='#7E57A0';EDGE='#344454';GREY='#E7EDF1';TEAL='#187D72'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources=[ROOT/'continuum_fem.py',ROOT/'continuum_campaign.py',ROOT/'shell3d/run_shell.py',
         ROOT/'shell3d/designs_locked_v2.json',ROOT/'continuum2d/confirmed/campaign_designs_v2.json',
         ROOT/'quadratic_baseline.py',ROOT/'equivariant_models.py',ROOT/'gram_equivariant.py']
hashes={str(p.relative_to(ROOT)):sha(p) for p in sources}
plane=json.loads((ROOT/'continuum2d/confirmed/campaign_designs_v2.json').read_text())[1]
shell=json.loads((ROOT/'shell3d/designs_locked_v2.json').read_text())['designs'][0]

def arrow(ax,a,b,color=EDGE,lw=1.1,scale=8,style='-|>',zorder=8):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=scale,lw=lw,color=color,zorder=zorder))

def dim(ax,a,b,text,offset=(0,0),textoffset=(0,0),fs=8):
    a=np.array(a,float);b=np.array(b,float);o=np.array(offset,float)
    for v in (a,b):ax.plot([v[0],v[0]+o[0]],[v[1],v[1]+o[1]],color='#687985',lw=.55,zorder=6)
    arrow(ax,a+o,b+o,lw=.65,scale=5,style='<->',zorder=6)
    mid=(a+b)/2+o+np.array(textoffset)
    ax.text(*mid,text,ha='center',va='center',fontsize=fs,color=EDGE,
            bbox=dict(fc='white',ec='none',pad=.15),zorder=9)

def save(fig,stem):
    for ext in ['pdf','svg','png']:fig.savefig(OUT/f'{stem}.{ext}',dpi=300,facecolor='white')
    plt.close(fig)

# Geometry figure: two source-defined geometries plus opening and cross-section
# details. The section detail uses a different horizontal/vertical scale.
fig=plt.figure(figsize=(W,148/25.4))
ax=fig.add_axes([.065,.615,.61,.265]);ax.axis('off');ax.set_aspect('equal')
L=plane['L'];cx=plane['cx'];cy=plane['cy'];rx=plane['rx'];ry=plane['ry']
ax.add_patch(Rectangle((0,-.5),L,1,fc=GREY,ec=EDGE,lw=.9,zorder=1))
ax.add_patch(Ellipse((cx,cy),2*rx,2*ry,fc='white',ec=EDGE,lw=.9,zorder=2))
ax.plot([0,L],[0,0],ls=(0,(3,2)),color='#9BA9B3',lw=.55,zorder=0)
for x in [0,L]:ax.plot([x,x],[-.5,.5],color=BLUE,lw=2.5,zorder=4)
ax.scatter([0],[0],marker='D',s=22,fc=BLUE,ec='white',lw=.6,zorder=9)
for j,x in enumerate(np.array([.25,.5,.75])*L,1):
    a=x-.03*L;b=x+.03*L
    ax.plot([a,b],[.5,.5],color=TEAL,lw=3.5,zorder=5)
    for xx in np.linspace(a,b,3):arrow(ax,(xx,.91),(xx,.53),color=ORANGE,lw=.9,scale=6)
    ax.text(x,1.00,rf'$F_{j}$',ha='center',va='bottom',fontsize=9,color=ORANGE)
    ax.text(x,-.67,rf'${j/4:g}L$',ha='center',va='top',fontsize=8,color=EDGE)
ax.scatter([cx],[cy],s=8,c=EDGE,zorder=9)
ax.annotate(r'$(c_x,c_y)$',xy=(cx,cy),xytext=(cx+.65,-.25),fontsize=8,
    arrowprops=dict(arrowstyle='-',lw=.65,color=EDGE),ha='left',va='center',color=EDGE)
dim(ax,(0,-.5),(L,-.5),'$L$',offset=(0,-.48),textoffset=(0,-.04))
dim(ax,(0,-.5),(0,.5),'$H=1$ m',offset=(-.48,0),textoffset=(-.06,0))
for vec,lab in [(np.array([.30,0]),'$x$'),(np.array([0,.30]),'$y$')]:
    origin=np.array([-.68,.79]);arrow(ax,origin,origin+vec,lw=.8,scale=5)
    ax.text(*(origin+vec+np.array([.03,.03])),lab,fontsize=8,color=EDGE)
ax.set_xlim(-.8,L+.25);ax.set_ylim(-1.13,1.18)
fig.text(.045,.935,'(a) Plane-stress web: three retained loads',ha='left',fontsize=9.5,weight='bold',color=EDGE)
fig.text(.07,.590,r'$u_y=0$ on both end edges; $u_x=0$ at one left node.',fontsize=8.1,color=EDGE)
fig.text(.07,.566,r'Thickness $t=0.012$ m; positive $F_j$ acts along $-y$.',fontsize=8.1,color=EDGE)

# Opening detail: exact ellipse definition and signed centre offset.
ah=fig.add_axes([.755,.655,.21,.24]);ah.axis('off');ah.set_aspect('equal')
ah.add_patch(Ellipse((0,0),1.2,.9,fc='#F5F8FA',ec=EDGE,lw=.9))
ah.plot([-.77,.83],[0,0],color='#8C9BA6',lw=.65,ls='--')
ah.plot([0,0],[-.65,.69],color='#8C9BA6',lw=.65,ls='--')
arrow(ah,(0,0),(.6,0),lw=.8,scale=6,style='<->');ah.text(.3,.105,'$r_x$',ha='center',fontsize=9)
arrow(ah,(0,0),(0,.45),lw=.8,scale=6,style='<->');ah.text(.10,.25,'$r_y$',ha='left',fontsize=9)
ah.scatter([0],[0],s=9,c=EDGE);ah.text(-.05,-.60,r'Centre $(c_x,c_y)$',ha='center',fontsize=8)
ah.set_xlim(-.8,.9);ah.set_ylim(-.72,.73)
fig.text(.735,.935,'(c) Web opening',fontsize=9.5,weight='bold',color=EDGE)
fig.text(.738,.615,r'$\frac{(x-c_x)^2}{r_x^2}+\frac{(y-c_y)^2}{r_y^2}=1$',fontsize=10,color=EDGE)

# Axonometric shell midsurfaces, not native FE output.
ab=fig.add_axes([.06,.255,.61,.245]);ab.axis('off');ab.set_aspect('equal')
L=shell['L'];B=shell['B'];cx=shell['cx'];cy=shell['cy'];rx=shell['rx'];ry=shell['ry']
def proj(x,y,z):return np.asarray([x+.9*z,y-.9*z])
def face(points,fc,zorder=2,ec=EDGE,lw=.8):
    ab.add_patch(Polygon([proj(*p) for p in points],closed=True,fc=fc,ec=ec,lw=lw,zorder=zorder))
face([(0,-.5,-B/2),(L,-.5,-B/2),(L,-.5,B/2),(0,-.5,B/2)],'#D1DCE3',1)
face([(0,-.5,0),(L,-.5,0),(L,.5,0),(0,.5,0)],'#E9EEF2',2)
theta=np.linspace(0,2*np.pi,181)
ab.add_patch(Polygon([proj(cx+rx*np.cos(t),cy+ry*np.sin(t),0) for t in theta],closed=True,
                    fc='white',ec=EDGE,lw=.85,zorder=3))
face([(0,.5,-B/2),(L,.5,-B/2),(L,.5,B/2),(0,.5,B/2)],'#D4E0E7',4)
for end in [0,L]:
    for ys,zs in [([-.5,.5],[0,0]),([-.5,-.5],[-B/2,B/2]),([.5,.5],[-B/2,B/2])]:
        pp=np.array([proj(end,y,z) for y,z in zip(ys,zs)]);ab.plot(pp[:,0],pp[:,1],color=BLUE,lw=2,zorder=6)
ab.scatter(*proj(0,0,0),marker='D',s=22,fc=BLUE,ec='white',lw=.5,zorder=10)
for j,x in enumerate(np.array([.25,.5,.75])*L,1):
    xa,xb=x-.03*L,x+.03*L;za,zb=.05*B,.45*B
    face([(xa,.5,za),(xb,.5,za),(xb,.5,zb),(xa,.5,zb)],'#65B8AF',7,TEAL,.8)
    start=proj(x,.5,.25*B)
    # Positive force directions start at the physical patch centroid.
    arrow(ab,start,proj(x,1.03,.25*B),color=ORANGE,lw=1.1,scale=7)
    arrow(ab,start,proj(x,.5,.25*B+.47),color=PURPLE,lw=1.1,scale=7)
    ab.text(*proj(x,1.12,.25*B),rf'$F_{{Y{j}}}$',ha='center',fontsize=8.5,color=ORANGE)
    zz=proj(x,.5,.25*B+.56);ab.text(zz[0]-.16,zz[1]-.12,rf'$F_{{Z{j}}}$',ha='right',va='center',fontsize=8.5,color=PURPLE)
dim(ab,proj(0,-.5,0),proj(L,-.5,0),'$L$',offset=(0,-.40),textoffset=(0,-.03))
o=proj(-.86,-.24,0)
for vec,lab,c in [(np.array([.42,0]),'$x$',EDGE),(np.array([0,.42]),'$y$',ORANGE),(np.array([.27,-.27]),'$z$',PURPLE)]:
    arrow(ab,o,o+vec,color=c,scale=6,lw=.8);ab.text(*(o+vec+np.array([.02,.02])),lab,color=c,fontsize=8)
ab.set_xlim(-1.20,L+.65);ab.set_ylim(-1.10,1.35)
fig.text(.045,.520,'(b) Shell I-beam: six retained loads',fontsize=9.5,weight='bold',color=EDGE)
fig.text(.07,.227,r'$u_y=u_z=0$ on both end sections; one left node has $u_x=0$.',fontsize=8.0,color=EDGE)
fig.text(.07,.203,'Rotations remain free. Web and flanges share their junctions.',fontsize=8.0,color=EDGE)

# Cross-section: the shown geometry is a shell midsurface model, H is not the
# outer-to-outer depth. Horizontal and vertical drawing scales differ.
ac=fig.add_axes([.766,.268,.20,.245]);ac.axis('off')
tw=shell['tw'];tf=shell['tf']
ac.add_patch(Rectangle((-tw/2,-.5),tw,1,fc=GREY,ec=EDGE,lw=.7))
for y in [-.5,.5]:ac.add_patch(Rectangle((-B/2,y-tf/2),B,tf,fc='#D4E0E7',ec=EDGE,lw=.7))
ac.plot([0,0],[-.62,.72],ls='--',color='#8C9BA6',lw=.65)
ac.plot([-B*.7,B*.82],[.5,.5],ls='--',color='#8C9BA6',lw=.55)
ac.plot([.05*B,.45*B],[.5,.5],color=TEAL,lw=4,zorder=4)
ac.scatter([.25*B],[.5],s=14,c=TEAL,zorder=6)
dim(ac,(-B/2,.5),(B/2,.5),'$B$',offset=(0,.24),textoffset=(0,.02))
dim(ac,(-B/2,-.5),(-B/2,.5),'$H=1$ m',offset=(-.20*B,0),textoffset=(-.02*B,0),fs=8)
ac.annotate('$t_w$',xy=(tw/2,-.02),xytext=(.56*B,-.07),ha='left',fontsize=9,
    arrowprops=dict(arrowstyle='-',lw=.65,color=EDGE))
ac.annotate('$t_f$',xy=(.38*B,-.5),xytext=(.55*B,-.42),ha='left',fontsize=9,
    arrowprops=dict(arrowstyle='-',lw=.65,color=EDGE))
arrow(ac,(0,.96),(.40*B,.96),color=PURPLE,lw=.8,scale=6);ac.text(.45*B,.96,'$+z$',fontsize=8.5,va='center',color=PURPLE)
ac.set_xlim(-.88*B,.93*B);ac.set_ylim(-.72,1.08)
fig.text(.735,.550,'(d) Shell section',fontsize=9.5,weight='bold',color=EDGE)
fig.text(.735,.235,r'Top patch: $z/B\in[0.05,0.45]$',fontsize=8,color=EDGE)
fig.text(.735,.212,r'Centroid: $z=B/4$',fontsize=8,color=EDGE)

# Shared definitions; these are scientific content, not production notes.
fig.add_artist(FancyBboxPatch((.045,.035),.915,.125,transform=fig.transFigure,
    boxstyle='round,pad=0.008,rounding_size=0.012',fc='#F3F7F9',ec='#B7C9D4',lw=.7))
fig.text(.065,.132,r'Patch centres: $x_j/L=\{0.25,0.50,0.75\}$; longitudinal patch length: $\ell_p=0.06L$.',fontsize=8.2,color=EDGE)
fig.text(.065,.097,r'Work-conjugate response: $\mathbf{q}_h=\mathbf{B}_h^{\mathsf{T}}\mathbf{u}_h$,   $\mathbf{C}_h=\mathbf{B}_h^{\mathsf{T}}\mathbf{K}_h^{-1}\mathbf{B}_h$.',fontsize=9,color=EDGE)
fig.text(.065,.061,r'$E=200$ GPa, $\nu=0.3$; Basis load magnitude $F_0=10$ kN. Arrows show positive load directions.',fontsize=8.2,color=EDGE)
save(fig,'fig_geometry_load_spaces')

# Method workflow. The three stages use separate data; the numerical reference
# is absent from accepted online prediction inputs.
fig=plt.figure(figsize=(W,155/25.4));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
xs=[.025,.355,.685];cw=.29;centers=[x+cw/2 for x in xs]
headers=['Development','Independent calibration','Online prediction']
palette=[('#F0F6FA','#6E9DB7'),('#F1F7F3','#74A58B'),('#F4F1F8','#9A84B4')]
for x,title,(fc,ec) in zip(xs,headers,palette):
    ax.add_patch(FancyBboxPatch((x,.248),cw,.69,boxstyle='round,pad=.008,rounding_size=.012',fc=fc,ec=ec,lw=.9))
    ax.text(x+cw/2,.912,title,ha='center',va='center',fontsize=9.4,weight='bold',color=EDGE)

def box(col,cy,lines,h=.108,fs=8.5):
    x=xs[col]+.012;ww=cw-.024
    ax.add_patch(FancyBboxPatch((x,cy-h/2),ww,h,boxstyle='round,pad=.008,rounding_size=.008',fc='white',ec=palette[col][1],lw=.65,zorder=3))
    ax.text(x+ww/2,cy,'\n'.join(lines),ha='center',va='center',fontsize=fs,linespacing=1.35,color=EDGE,zorder=5)

ys=[.812,.661,.510,.350]
box(0,ys[0],['Geometry and FE hierarchy','2D: plane-stress web','3D: shell I-beam'])
box(0,ys[1],[r'Operators $\mathbf{C}_\ell,\mathbf{C}_a,\mathbf{C}_r$',r'Physical load Gram matrix $\mathbf{G}$',r'Match load and response weights'])
box(0,ys[2],['Fit: 256; selection: 64',r'Learn invariant coefficients $a_k$',r'Build the tangent correction $\mathbf{T}$'])
box(0,ys[3],['Refit on 320 geometries','Four-fold held-out errors','Fix correction and error score'],h=.118)
box(1,ys[0],['100 IID geometries','Compute inputs and reference'])
box(1,ys[1],['Apply fixed model and score',r'Energy error $e_{E,i}$; score $s_i$','No parameter updates'])
box(1,ys[2],['8 thresholds; 4 tolerances',r'Binomial upper bound $U_{\varepsilon,\tau}$','32 simultaneous comparisons'])
box(1,ys[3],['Choose greatest acceptance',r'subject to $U_{\varepsilon,\tau}\leq 10\%$','95% joint confidence'],h=.118,fs=8.2)
box(2,ys[0],['New geometry','Solve two input meshes',r'Obtain $\mathbf{C}_\ell,\mathbf{C}_a,\mathbf{G}$'])
box(2,ys[1],[r'$\mathbf{T}=\mathrm{cap}\!\left(d\sum_{k=1}^{6}a_k\mathbf{E}_k\right)$',r'$\widehat{\mathbf{C}}=\mathbf{L}_a\exp(\mathbf{T})\mathbf{L}_a^{\mathsf{T}}$',r'Evaluate fixed score $s$'],fs=8.6)
for col in [0,1]:
    for y1,y2 in zip(ys[:-1],ys[1:]):arrow(ax,(centers[col],y1-.058),(centers[col],y2+.061),scale=7,lw=.9)
arrow(ax,(centers[2],ys[0]-.058),(centers[2],ys[1]+.058),scale=7,lw=.9)
dc=(centers[2],.492);dx=.105;dy=.055
ax.add_patch(Polygon([(dc[0],dc[1]+dy),(dc[0]+dx,dc[1]),(dc[0],dc[1]-dy),(dc[0]-dx,dc[1])],closed=True,
    fc='white',ec=palette[2][1],lw=.8,zorder=4))
ax.text(*dc,r'$s\leq\tau_\varepsilon$?',ha='center',va='center',fontsize=9,zorder=5,color=EDGE)
arrow(ax,(centers[2],ys[1]-.058),(centers[2],dc[1]+dy+.004),scale=7,lw=.9)
for cx,lines,fc in [(xs[2]+.07,['Accept',r'$\widehat{\mathbf{C}}$'],'#E7F3EF'),(xs[2]+.22,['Solve reference',r'$\mathbf{C}_r$'],'#F8EEE8')]:
    ax.add_patch(FancyBboxPatch((cx-.058,.295),.116,.087,boxstyle='round,pad=.005,rounding_size=.007',fc=fc,ec=palette[2][1],lw=.65,zorder=3))
    ax.text(cx,.338,'\n'.join(lines),ha='center',va='center',fontsize=8.2,linespacing=1.3,color=EDGE)
for xx,side,txt in [(xs[2]+.07,-1,'Yes'),(xs[2]+.22,1,'No')]:
    pts=[(dc[0]+side*dx*.7,dc[1]-dy*.3),(xx,.415),(xx,.388)]
    ax.plot([p[0] for p in pts[:2]],[p[1] for p in pts[:2]],color=EDGE,lw=.9,zorder=5)
    arrow(ax,pts[1],pts[2],scale=7,lw=.9)
    ax.text(xx+side*.015,.420,txt,ha='center',fontsize=8,color=EDGE)

# Carry the frozen model through calibration; the calibration changes only the
# acceptance policy. Routed arrows stay in the gaps between stages.
for x0,x1,y0,y1,txt in [(xs[0]+cw+.002,xs[1]-.002,ys[3],ys[1],'Fixed model + score'),
                       (xs[1]+cw+.002,xs[2]-.002,ys[3],ys[0],'Fixed model + policy')]:
    xm=(x0+x1)/2
    ax.plot([x0,xm,xm],[y0,y0,y1],color='#637684',lw=.9,zorder=7)
    arrow(ax,(xm,y1),(x1,y1),scale=6,lw=.9)
    ax.text(xm,(y0+y1)/2,txt,rotation=90,ha='center',va='center',fontsize=8,color='#536875',bbox=dict(fc='white',ec='none',pad=.3))

ax.text(.035,.218,r'References: 2D PLANE182, $h_r=0.02625$ m;',ha='left',va='center',fontsize=8.2,color=EDGE)
ax.text(.035,.193,r'3D SHELL281, $h_r=0.04$ m.',ha='left',va='center',fontsize=8.2,color=EDGE)
ax.add_patch(FancyBboxPatch((.04,.045),.92,.105,boxstyle='round,pad=.008,rounding_size=.012',fc='#F5F7F9',ec='#ABBBC6',lw=.8))
ax.text(.5,.120,'Independent tests: 128 IID and 64 larger-opening cases per benchmark',ha='center',va='center',fontsize=8.6,weight='bold',color=EDGE)
ax.text(.5,.079,'Accuracy · coordinate consistency · reference checks · computational cost',ha='center',va='center',fontsize=8.2,color=EDGE)
arrow(ax,(centers[2],.247),(centers[2],.158),scale=7,lw=.9)
save(fig,'fig_training_calibration_prediction')

captions={
'fig_geometry_load_spaces':"Mechanical models and retained load spaces. Panels (a) and (b) show source-defined plane-stress and shell geometries; panels (c) and (d) define the opening and shell section. Each model uses three longitudinal patches centred at one-quarter, one-half and three-quarters of the span. Their longitudinal extent is 0.06L. The plane-stress ports act downward on the top edge. Each shell patch lies on the top-flange midsurface, y=0.5 m, over z/B in [0.05,0.45], and supplies independent positive-Y and positive-Z loads. Its transverse centroid is z=B/4. The six-port ordering is (Y1,Y2,Y3,Z1,Z2,Z3). Blue end lines denote the stated translational restraints; the diamond identifies a single axial restraint at an existing left-end node nearest the web centre. Shell rotations remain free. H=1 m is the flange-midsurface separation, not the outer depth. The same physical weights define distributed loading and measured response. The restrained stiffness K_h and nodal force map B_h give the displacement vector u_h and measured port response q_h; C_h is the retained compliance matrix in m/N. F_0 is the force used to extract each compliance column. Drawings are schematics, not ANSYS contours; panel scales differ, and the shell section uses separate horizontal and vertical drawing scales.",
'fig_training_calibration_prediction':"Development, independent calibration and online compliance prediction. Each benchmark uses 256 fitting and 64 selection geometries, followed by refitting on all 320 development geometries. Four-fold out-of-fold development errors supply the fixed ranking score; errors from the final 320-case refit do not fit the score. Calibration uses 100 independent IID geometries and selects an acceptance threshold from eight candidates fixed from development at each of four fixed energy-error tolerances. The 32-comparison binomial procedure provides a 95% calibration-family confidence statement for the accepted-case exceedance risk Pr(e_E>epsilon | s<=tau_epsilon)<=0.10 within the calibration population, separately for each benchmark. It does not provide a deterministic per-case or distribution-shift guarantee. Online prediction requires both lower and anchor FE operators and the physical load Gram matrix. The tangent reconstruction preserves positive definiteness for admissible inputs; L_a denotes the Cholesky factor of the anchor, C_a=L_a L_a^T. The discrepancy is D=-log(L_a^{-1} C_l L_a^{-T}), d=max(||D||_F,10^{-12}), and E_k are the six normalized symmetric generators formed from D/d and the whitened, trace-normalized physical Gram matrix. The cap rescales a raw tangent T_0 by min(1,kappa d/max(||T_0||_F,10^{-30})); kappa is fixed using development data before calibration. A rejected prediction incurs a reference solve. If no threshold meets the risk criterion, the policy uses the reference for every case. The numerical reference is absent from an accepted prediction's inputs. Final evaluation uses 128 IID and 64 larger-opening cases per benchmark; those cases do not update the model or the policy. The two benchmark models are trained separately."
}
(OUT/'captions.md').write_text('\n\n'.join(f'## {k}\n\n{v}' for k,v in captions.items())+'\n',encoding='utf-8')
assert hashes=={str(p.relative_to(ROOT)):sha(p) for p in sources}
manifest={
 'source_sha256':hashes,'source_files_unchanged':True,'figure_code_sha256':sha(__file__),
 'geometry_examples':{'plane':plane,'shell':shell},'figure_width_mm':180,
 'drawing_type':'original schematic; no learned or native FE field represented',
 'mechanical_conventions':{'patch_centres_span_fractions':[.25,.5,.75],'patch_length_fraction':.06,
    'shell_patch_z_fraction':[.05,.45],'shell_patch_centroid_z_fraction':.25,
    'plane_positive_direction':'-Y','shell_positive_directions':['+Y','+Z'],
    'shell_port_order':['Y1','Y2','Y3','Z1','Z2','Z3'],
    'plane_end_constraints':['UY=0 on both end edges','UX=0 at one left corner node nearest y=0'],
    'shell_end_constraints':['UY=UZ=0 on both end sections','UX=0 at one left corner node nearest (y,z)=(0,0)'],
    'explicit_shell_rotation_constraints':[],'web_height_or_shell_midsurface_separation_m':1.,
    'material_E_Pa':2e11,'poisson_ratio':.3,'basis_force_N':1e4},
 'reference_roles':{'plane':'PLANE182 refined_reference h=0.02625 m','shell':'SHELL281 quadratic_reference h=0.04 m'},
 'counts_per_benchmark':{'fitting':256,'selection':64,'calibration':100,'test_IID':128,'test_larger_openings':64},
 'model_results_shown':False,'fe_jobs_or_model_fits':0
}
(OUT/'schematic_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps({'output':str(OUT),'figures':2,'inputs_unchanged':True},indent=2))
