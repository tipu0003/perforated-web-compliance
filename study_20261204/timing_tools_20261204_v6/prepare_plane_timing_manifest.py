"""Write a concrete inference manifest from the existing frozen plane lock.

Reads hashes and metadata only, never deserializes or fits a model. Each cold
inference uses the exact existing shared model archive; that conservative
packaging cost is explicitly included for every timed learned comparator.
"""
from pathlib import Path
import argparse,json
import benchmark_complete_workflows_v2 as v2
import timing_locked_plane_model_adapter as adapter

MODELS=[('gram','mid_fine__gram_equivariant','mid_fine','full_two_mesh'),
 ('full_packed','mid_fine__packed_full_log_krr','mid_fine','full_two_mesh'),
 ('global_scalar','mid_fine__global_scalar','mid_fine','full_two_mesh'),
 ('three_mesh','three_mesh__three_mesh_equivariant','three_mesh','full_three_mesh'),
 ('full_additive','mid_fine__additive_full_krr','mid_fine','full_two_mesh')]

def build_manifest(root):
    root=Path(root).resolve();lockpath=root/'locked_model_selection.json';lock=json.loads(lockpath.read_text())
    if v2.sha(lockpath)!=adapter.EXPECTED_PRIMARY_LOCK:raise ValueError('Unexpected plane model lock; preserve the original study')
    source_hashes={str(root/name):value for name,value in lock['source_sha256'].items()}
    source_hashes.update({str(lockpath):v2.sha(lockpath),str(lockpath.with_suffix('.sha256')):v2.sha(lockpath.with_suffix('.sha256')),
        str(Path(adapter.__file__).parent/'timing_locked_model_adapter.py'):v2.sha(Path(adapter.__file__).parent/'timing_locked_model_adapter.py')})
    modelpath=root/lock['model_file']
    if v2.sha(modelpath)!=lock['model_sha256']:raise ValueError('Frozen plane model archive changed')
    rows=[]
    for name,key,workflow,api in MODELS:
        config=dict(api=api,family='2d',model_key=key,model_lock=str(lockpath),model_lock_sha256=v2.sha(lockpath),
                    pair=workflow,explicit_gram='gram_equivariant' in key)
        adapter.verify_config(config,production=True)
        rows.append(dict(name=name,workflow=workflow,adapter=str(Path(adapter.__file__).resolve()),adapter_sha256=v2.sha(adapter.__file__),
            model_file=str(modelpath),model_file_sha256=lock['model_sha256'],source_hashes=source_hashes,config=config,offline_evidence={}))
    return dict(schema='complete-fem-inference-manifest-v1',models=rows,
        model_preparation='No refit or deserialization; exact existing frozen model archive.',
        packaging_scope='Every method receives a cold process and loads the original shared archive. Costs describe this reproducible implementation, not minimal standalone deployment.',
        offline_costs='Unknown until measured immutable generation and training evidence is supplied; no zero-cost substitution.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    data=v2.encoded(build_manifest(a.root))
    if a.output.exists():raise FileExistsError('Preserve existing manifest: '+str(a.output))
    with a.output.open('xb') as f:f.write(data)
    Path(str(a.output)+'.sha256').write_text(v2.sha(a.output)+'\n')
    print(json.dumps(dict(path=str(a.output),sha256=v2.sha(a.output),models=5,models_fit=0)))
if __name__=='__main__':main()
