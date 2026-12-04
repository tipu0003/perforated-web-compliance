"""Algebraic verification, not an empirical FE accuracy assessment."""
import json
from pathlib import Path
import numpy as np
from equivariant_models import (EquivariantCorrection, GlobalScalarCorrection,
    PackedLogCorrection, ThreeMeshEquivariantCorrection, spectral, relative_energy_error, spectral_expressivity)

rng = np.random.default_rng(91284)

def spd(m, condition):
    q, _ = np.linalg.qr(rng.normal(size=(m,m)))
    return (q*np.geomspace(1, condition, m))@q.T

def data(n,m,condition=20,repeated=False):
    high=[];low=[];target=[];geometry=rng.uniform(.2,.8,(n,2))
    for x in geometry:
        h=spd(m,condition)
        r=np.linalg.cholesky(h)
        q,_=np.linalg.qr(rng.normal(size=(m,m)))
        eig=np.full(m,.02) if repeated else rng.uniform(.003,.08,m)
        d=(q*eig)@q.T
        t=(.5+.1*x[0])*d + .05*(d@d)
        high.append(h);low.append(r@spectral(-d,np.exp)@r.T)
        target.append(r@spectral(t,np.exp)@r.T)
    return np.array(low),np.array(high),np.array(target),geometry

def transform(a,matrices):
    return a.swapaxes(-1,-2)@matrices@a

def changes(n,m,condition=7):
    ret=[]
    for _ in range(n):
        u,_=np.linalg.qr(rng.normal(size=(m,m)))
        v,_=np.linalg.qr(rng.normal(size=(m,m)))
        ret.append(u@np.diag(np.geomspace(1,condition,m))@v.T)
    return np.array(ret)

train=data(48,3)
model=EquivariantCorrection(ridge=1e-5,max_centers=24).fit(*train[:3],geometry=train[3])
scalar=EquivariantCorrection(basis='scalar',ridge=1e-5,max_centers=24).fit(*train[:3],geometry=train[3])
global_spectral=EquivariantCorrection(kernel='constant').fit(*train[:3],geometry=train[3])
global_scalar=GlobalScalarCorrection().fit(*train[:3],geometry=train[3])
packed=PackedLogCorrection(ridge=1e-5,max_centers=24).fit(*train[:3],geometry=train[3])
report={"verification_type":"algebraic manufactured-operator checks; no finite-element evidence", "checks":{}}
for m in [3,6,9]:
    lo,hi,tar,x=data(12,m)
    a=changes(len(x),m)
    p=model.predict(lo,hi,x)
    pt=model.predict(transform(a,lo),transform(a,hi),x)
    expected=transform(a,p)
    error=relative_energy_error(pt,expected)
    assert error.max()<2e-8, (m,error.max())
    assert np.min(np.linalg.eigvalsh(p))>0
    err1=relative_energy_error(p,tar)
    err2=relative_energy_error(transform(a,p),transform(a,tar))
    assert np.max(abs(err1-err2))<1e-9
    report['checks'][f'ports_{m}']={"max_congruence_energy_error":float(error.max()),"min_eigenvalue":float(np.linalg.eigvalsh(p).min()),"energy_metric_invariance":float(np.max(abs(err1-err2)))}
    for name,mdl in [('scalar',scalar),('global_spectral',global_spectral),('global_scalar',global_scalar)]:
        pp=mdl.predict(lo,hi,x)
        ppt=mdl.predict(transform(a,lo),transform(a,hi),x)
        ee=relative_energy_error(ppt,transform(a,pp)).max()
        assert ee<2e-8,(name,m,ee)
    if m==3:
        pp=packed.predict(lo,hi,x)
        ppt=packed.predict(transform(a,lo),transform(a,hi),x)
        ee=relative_energy_error(ppt,transform(a,pp)).max()
        report['checks']['packed_counterexample']={"max_congruence_energy_error":float(ee)}
        assert ee>1e-6  # Demonstrates a real distinction from coordinate regression.

lo,hi,tar,x=data(16,6,repeated=True)
deg=EquivariantCorrection(ridge=1e-4,max_centers=12).fit(lo,hi,tar,x)
p=deg.predict(lo,hi,x)
a=changes(16,6)
err=relative_energy_error(deg.predict(transform(a,lo),transform(a,hi),x),transform(a,p)).max()
assert err<2e-8,err
diag=spectral_expressivity(lo,hi,tar)
assert np.max(diag['relative_noncommuting_target'])<1e-10
report['checks']['repeated_eigenvalues']={"max_congruence_energy_error":float(err),"max_noncommuting_target":float(diag['relative_noncommuting_target'].max())}

lo,hi,tar,x=data(8,6,condition=1e6)
a=changes(8,6,condition=100)
p=model.predict(lo,hi,x)
err=relative_energy_error(model.predict(transform(a,lo),transform(a,hi),x),transform(a,p)).max()
assert err<5e-5,err
report['checks']['ill_conditioned']={"anchor_condition":1e6,"basis_condition":100,"max_congruence_energy_error":float(err),"tolerance":5e-5}

lo,hi,tar,x=data(8,3)
try:
    model.predict(-lo,hi,x)
except np.linalg.LinAlgError:
    report['checks']['non_spd_input_rejected']=True
else:
    raise AssertionError('non-SPD input accepted')

# The median scalar model must recover an exact scalar law at unobserved loads.
r=np.linalg.cholesky(hi)
from equivariant_models import contexts
d=contexts(lo,hi)['D']
exact=r@spectral(.63*d,np.exp)@r.swapaxes(-1,-2)
law=GlobalScalarCorrection().fit(lo,hi,exact,x)
ee=relative_energy_error(law.predict(lo,hi,x),exact).max()
assert abs(law.alpha_-.63)<1e-10 and ee<1e-11
report['checks']['exact_scalar_law']={"alpha":law.alpha_,"max_relative_energy_error":float(ee)}

def three_data(n,m):
    low,high,target,x=data(n,m)
    middle=[]
    for h in high:
        rr=np.linalg.cholesky(h)
        qq,_=np.linalg.qr(rng.normal(size=(m,m)))
        dd=(qq*rng.uniform(.001,.025,m))@qq.T
        middle.append(rr@spectral(-dd,np.exp)@rr.T)
    return low,np.asarray(middle),high,target,x

lo,mi,hi,tar,x=three_data(36,3)
three=ThreeMeshEquivariantCorrection(ridge=1e-4,max_centers=18).fit(lo,mi,hi,tar,x)
for m in [3,6,9]:
    lo,mi,hi,tar,x=three_data(8,m)
    a=changes(8,m)
    p=three.predict(lo,mi,hi,x)
    pt=three.predict(transform(a,lo),transform(a,mi),transform(a,hi),x)
    ee=relative_energy_error(pt,transform(a,p)).max()
    assert ee<3e-8,(m,ee)
    report['checks'][f'three_mesh_ports_{m}']={"max_congruence_energy_error":float(ee),"min_eigenvalue":float(np.linalg.eigvalsh(p).min())}

# Fitting itself must not depend on the arbitrary port coordinates.
lo,hi,tar,x=train
a=changes(len(x),3)
refit=EquivariantCorrection(ridge=1e-5,max_centers=24).fit(transform(a,lo),transform(a,hi),transform(a,tar),x)
pp=model.predict(lo,hi,x)
qq=refit.predict(lo,hi,x)
ee=relative_energy_error(qq,pp).max()
assert ee<3e-8,ee
report['checks']['fit_coordinate_invariance']={"max_energy_difference":float(ee)}
report['status']='PASS'
Path(__file__).with_name('equivariant_algebraic_checks.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
