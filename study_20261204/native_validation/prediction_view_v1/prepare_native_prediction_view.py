"""Make a hash-bound view of four fixed, previously evaluated port operators.

This extracts stored arrays only. It does not import a model, refit, predict,
choose cases from errors, or construct a displacement/stress field.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np

PRIMARY='mid_fine__gram_equivariant'
EXPECTED_IDS=['dec04_test_ID_000','dec04_test_ID_064','dec04_test_shift_000','dec04_test_shift_032']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(ok,message):
    if not ok:raise RuntimeError(message)
def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')

def prepare(source,records,report,selection,export_manifest,output):
    paths=dict(predictions=source,records=records,evaluation_report=report,selection=selection,
               confirmed_export_manifest=export_manifest)
    before={key:sha(path) for key,path in paths.items()}
    require(not output.exists(),'Use a new output directory; existing evidence is immutable')
    export=read(export_manifest)['files']
    for key,rel in [('predictions','test_evaluation/predictions.npz'),('records','test/records.json'),
                    ('evaluation_report','test_evaluation/evaluation_report.json')]:
        require(before[key]==export[rel],'Confirmed export hash mismatch: '+key)
    meta=read(report);frozen=read(selection)
    require(meta['stage']=='test' and meta['case_family']=='continuum2d' and
            meta['reference_level']=='refined_reference','Wrong confirmed evaluation scope')
    require(meta['primary_model']==PRIMARY,'Confirmed primary model differs from the fixed view')
    require(meta['data_sha256']==before['records'],'Evaluation data hash mismatch')
    ids=frozen['plane']['ids']
    require(ids==EXPECTED_IDS and frozen['results_inspected_for_selection'] is False,
            'Fixed display selection changed')
    rows=read(records);lookup={(r['id'],r['level']):r for r in rows}
    require(len(lookup)==len(rows),'Duplicate basis-record keys')
    with np.load(source,allow_pickle=False) as saved:
        all_ids=[str(v) for v in saved['ids']]
        require(len(set(all_ids))==len(all_ids)==meta['count'],'Invalid stored prediction ID inventory')
        require(saved[PRIMARY].shape==(len(all_ids),3,3),'Primary operator shape mismatch')
        indices=[all_ids.index(gid) for gid in ids]
        predicted=saved[PRIMARY][indices].copy()
        require(np.isfinite(predicted).all() and np.allclose(predicted,predicted.swapaxes(-1,-2),rtol=1e-12,atol=1e-12)
                and np.all(np.linalg.eigvalsh(predicted)>0),'Primary predictions must be finite symmetric SPD')
        for gid,index in zip(ids,indices):
            require(np.array_equal(saved['reference'][index],np.asarray(lookup[(gid,'refined_reference')]['C'])),
                    'Stored prediction/reference row alignment failed: '+gid)
            require(str(saved['splits'][index])==lookup[(gid,'refined_reference')]['split'],
                    'Stored split/reference row alignment failed: '+gid)
        splits=saved['splits'][indices].copy()
    output.mkdir(parents=True)
    view=output/'primary_port_predictions.npz'
    np.savez_compressed(view,ids=np.asarray(ids),prediction=predicted)
    with np.load(source,allow_pickle=False) as original,np.load(view,allow_pickle=False) as produced:
        require(produced.files==['ids','prediction'] and produced['ids'].tolist()==ids,
                'Native view schema/ordering mismatch')
        require(produced['prediction'].dtype==original[PRIMARY].dtype and
                produced['prediction'].tobytes()==original[PRIMARY][indices].tobytes(),
                'Extraction changed stored prediction bytes')
    require(before=={key:sha(path) for key,path in paths.items()},'A source changed during extraction')
    provenance=dict(status='STORED_ARRAY_VIEW_ONLY',primary_model=PRIMARY,ids=ids,source_indices=indices,
        splits=splits.tolist(),reference_level='refined_reference',prediction_shape=list(predicted.shape),
        units='nm/N',load_force_scale_N=10000.0,
        physical_convention='Positive port coefficients apply negative global FY; positive observed port displacement is downward.',
        port_displacement_formula='downward_port_displacement_m = 1e4 * 1e-9 * prediction @ load_coefficients',
        scope='Learned port displacement and energy only. Every native contour is an independently solved FE field.',
        selection_rule=frozen['rule'],results_inspected_for_selection=False,
        fit_performed=False,inference_performed=False,full_field_reconstruction=False,
        byte_exact_primary_array_subset=True,source_files_unchanged=True,
        source_paths={key:str(path.resolve()) for key,path in paths.items()},source_sha256=before,
        confirmed_lock_sha256=meta['lock_sha256'],view_file=view.name,view_sha256=sha(view))
    write(output/'prediction_view_manifest.json',provenance)
    hashes={p.name:sha(p) for p in output.iterdir() if p.is_file()}
    write(output/'sha256.json',hashes)
    return provenance

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--records',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--export-manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=prepare(a.source,a.records,a.report,a.selection,a.export_manifest,a.output)
    print(json.dumps({key:result[key] for key in ['status','primary_model','ids','view_sha256','byte_exact_primary_array_subset']}))

if __name__=='__main__':main()
