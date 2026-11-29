"""Read-only verification of released numerical evidence; no solver/training rerun."""
from pathlib import Path
import json, sys, csv, hashlib
import numpy as np
import pandas as pd
ROOT=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
OUT=ROOT/'verification_report.json'
def matrices(df):
    result=np.zeros((len(df),3,3))
    for i,j,key in [(0,0,'11'),(0,1,'12'),(0,2,'13'),(1,1,'22'),(1,2,'23'),(2,2,'33')]:
        result[:,i,j]=df['C'+key+'_nm_per_N'].to_numpy()
        result[:,j,i]=result[:,i,j]
    return result
def energy(pred,ref):
    val,vec=np.linalg.eigh((ref+ref.swapaxes(-1,-2))/2)
    assert np.min(val)>0
    inv=(vec*(1/np.sqrt(val))[:,None,:])@vec.swapaxes(-1,-2)
    e=inv@(pred-ref)@inv
    return np.max(np.abs(np.linalg.eigvalsh((e+e.swapaxes(-1,-2))/2)),axis=-1)
df=pd.read_csv(ROOT/'Dataset/geometry_mesh_compliance.csv')
basis=pd.read_csv(ROOT/'Dataset/basis_load_responses.csv')
cat=pd.read_csv(ROOT/'Dataset/geometry_catalogue.csv')
a=np.load(ROOT/'Dataset/confirmation_predictions.npz',allow_pickle=False)
lock=json.loads((ROOT/'Reproducibility/MF_ML/locked_method.json').read_text())
ids=a['ids'].astype(str); splits=a['split'].astype(str)
fit=set(lock['fit_ids']); selection=set(lock['selection_ids']); confirmation=set(ids)
assert len(df)==1746 and len(basis)==5238 and len(cat)==424
assert df.id.nunique()==424 and len(df[['id','level']].drop_duplicates())==1746
assert (df.level=='extra').sum()==50
assert len(fit)==248 and len(selection)==95 and len(confirmation)==128
assert not confirmation&fit and not confirmation&selection
assert all(sum(splits==s)==64 for s in ['confirm_ID','confirm_OOD'])
fine=df[df.level=='fine'].set_index('id').loc[ids]
np.testing.assert_allclose(matrices(fine),a['Y'],rtol=2e-14,atol=1e-12)
mat=matrices(df)
assert np.linalg.eigvalsh(mat).min()>0
ee=energy(a['PROPOSED'],a['Y'])
mid=energy(a['mid_FEM'],a['Y'])
assert np.all(ee<mid)
assert np.linalg.eigvalsh(a['PROPOSED']).min()>0
assert np.isfinite(a['PROPOSED']).all()
details=pd.read_csv(ROOT/'Tables/confirmation_geometry_errors.csv')
stored=details[details.model=='PROPOSED'].set_index('id').loc[ids].energy_error.to_numpy()
np.testing.assert_allclose(ee,stored,rtol=1e-10,atol=1e-13)
result={
 'counts':{'unique_geometries':int(df.id.nunique()),'operators':len(df),'basis_response_rows':len(basis),'extra_fine_operators':int((df.level=='extra').sum()),'fit':len(fit),'selection':len(selection),'confirmation':len(confirmation),'fit_selection_overlap':len(fit&selection),'confirmation_fit_overlap':len(confirmation&fit),'confirmation_selection_overlap':len(confirmation&selection)},
 'positive_definiteness':{'minimum_database_eigenvalue_nm_per_N':float(np.linalg.eigvalsh(mat).min()),'minimum_predicted_eigenvalue_nm_per_N':float(np.linalg.eigvalsh(a['PROPOSED']).min()),'predicted_finite':bool(np.isfinite(a['PROPOSED']).all()),'all_128_improve_over_mid_FE':bool(np.all(ee<mid))},
 'fine_reference':{},
}
for s in ['confirm_ID','confirm_OOD']:
    e=ee[splits==s]
    result['fine_reference'][s]={'n':int(sum(splits==s)),'median_energy_error_percent':float(100*np.median(e)),'p90_energy_error_percent':float(100*np.quantile(e,.9)),'maximum_energy_error_percent':float(100*max(e)),'mid_median_energy_error_percent':float(100*np.median(mid[splits==s]))}
assert abs(result['fine_reference']['confirm_ID']['median_energy_error_percent']-.0926)<.00005
assert abs(result['fine_reference']['confirm_OOD']['median_energy_error_percent']-.1992)<.00005
mix=pd.read_csv(ROOT/'Tables/independent_mixed_load_verification.csv')
assert len(mix)==24 and mix.id.nunique()==8 and set(mix.load_case)=={1,2,3}
q=mix[['ansys_u1_mm','ansys_u2_mm','ansys_u3_mm']].to_numpy()
qp=mix[['ml_u1_mm','ml_u2_mm','ml_u3_mm']].to_numpy()
dis=np.linalg.norm(qp-q,axis=1)/np.linalg.norm(q,axis=1)
np.testing.assert_allclose(dis,mix.ml_displacement_error.to_numpy(),rtol=1e-9,atol=1e-13)
# Independently apply archived operator to the stated force combinations.
im={i:j for j,i in enumerate(ids)}
pload=np.array([a['PROPOSED'][im[r.id]]@np.array([r.f1,r.f2,r.f3])*.01 for r in mix.itertuples()])
np.testing.assert_allclose(pload,qp,rtol=1e-12,atol=1e-12)
result['mixed_loads']={'n':len(mix),'geometries':int(mix.id.nunique()),'median_port_vector_error_percent':float(100*np.median(dis)),'maximum_port_vector_error_percent':float(100*max(dis)),'maximum_superposition_error':float(mix.superposition_error.max()),'maximum_equilibrium_error':float(mix.equilibrium_error.max())}
assert abs(result['mixed_loads']['median_port_vector_error_percent']-.0338)<.00005
assert abs(result['mixed_loads']['maximum_port_vector_error_percent']-.2672)<.00005
extra=df[(df.level=='extra')&df.id.isin(ids)].copy()
result['extra_fine_reference']={}
for s in ['confirm_ID','confirm_OOD']:
    g=extra[extra.split==s]
    p=np.array([a['PROPOSED'][im[i]] for i in g.id])
    err=energy(p,matrices(g))
    assert len(g)==13
    result['extra_fine_reference'][s]={'n':len(g),'median_energy_error_percent':float(100*np.median(err)),'maximum_energy_error_percent':float(100*max(err))}
assert abs(result['extra_fine_reference']['confirm_ID']['median_energy_error_percent']-.6703)<.00005
assert abs(result['extra_fine_reference']['confirm_OOD']['median_energy_error_percent']-1.7278)<.00005
# Confirm the basis-response export is exactly the stated 10 kN columns.
lookup={(r.id,r.level):mat[k] for k,r in enumerate(df.itertuples())}
basis_pred=np.array([lookup[r.id,r.level][:,int(r.load_port)-1]*r.force_N*1e-6 for r in basis.itertuples()])
np.testing.assert_allclose(basis_pred,basis[['u1_mm','u2_mm','u3_mm']].to_numpy(),rtol=1e-11,atol=1e-11)
with (ROOT/'source_manifest.csv').open(newline='',encoding='utf-8-sig') as stream:
    entries=list(csv.DictReader(stream))
for entry in entries:
    relative=Path(entry['relative_path'].replace(chr(92),'/'))
    assert not relative.is_absolute() and '..' not in relative.parts, str(relative)
    asset=ROOT/relative
    assert asset.is_file(), str(relative)
    assert asset.stat().st_size==int(entry['bytes']), str(relative)
    assert hashlib.sha256(asset.read_bytes()).hexdigest()==entry['sha256'], str(relative)
result['source_integrity']={'files_verified':len(entries),'algorithm':'SHA-256','all_match':True}
result['status']='PASS'
result['scope']='Independent recomputation from archived matrices and displacement records; no new ANSYS solves, training or bootstrap reruns.'
OUT.write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
