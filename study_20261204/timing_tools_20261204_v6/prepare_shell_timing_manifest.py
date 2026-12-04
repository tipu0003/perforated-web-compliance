"""Prepare a label-free, fixed-comparator shell timing manifest; never fit models."""
from pathlib import Path
import argparse,json
import benchmark_complete_workflows_v2 as v2
import timing_locked_model_adapter_v3 as adapter
import timing_frozen_policy_adapter_v3 as policy

FULL_HASH='b0835fe1d5dca29afed95cb979572d8ee520c265fc01151edcea79be52d27597'
PARTIAL_HASH='f9eaa59c140b3fed128b66a4b86ceabfc24868bb8bea4ada7350d737606b9a5e'
Q8_FAMILIES=('additive_full_krr','additive_krr','equivariant_quadratic','global_scalar',
 'global_spectral','gram_equivariant','graph_mf','learned_scalar','packed_full_log_krr',
 'packed_log_krr','pinti_published','pinti_tuned')
FULL_KEYS=tuple('quadratic_coarse_mid__'+s for s in Q8_FAMILIES)+(
 'three_mesh__global_tensor','three_mesh__three_mesh_equivariant',
 'mid_fine__gram_equivariant','mid_fine__packed_full_log_krr','mid_fine__global_scalar')
PARTIAL_KEYS=tuple('__'.join((study,strategy,'quadratic_coarse_mid',family))
 for study,families in [('response',('gram','coordinate','spectral','learned_scalar')),
                       ('projected',('gram','global_scalar','spectral','learned_scalar'))]
 for strategy in ('random_three','vertical_three') for family in families)

def route_config(key,lockpath):
    pair=key.split('__')[0]
    config=dict(family='shell3d',model_key=key,model_lock=str(lockpath),model_lock_sha256=v2.sha(lockpath))
    if 'pinti_' in key:
        config.update(api='one_anchor_graph',anchor='quadratic_mid')
        workflow='quadratic_midonly'
    else:
        config.update(api='full_three_mesh' if pair=='three_mesh' else 'full_two_mesh',
                      pair=pair,explicit_gram='gram_equivariant' in key)
        workflow=pair
    return config,workflow

def dependencies(root,lock,path):
    names={str((root/n).resolve()):h for n,h in lock['source_sha256'].items()}
    checksum=path.with_suffix('.sha256') if path.name=='locked_model_selection.json' else Path(str(path)+'.sha256')
    for p in (path,checksum,Path(adapter.__file__),Path(policy.__file__),Path(v2.__file__).with_name('timing_locked_model_adapter.py')):
        names[str(p.resolve())]=v2.sha(p)
    return names

def build_manifest(root):
    root=Path(root).resolve();fullpath=root/'locked_model_selection.json';partialpath=root/'locked_partial_studies.json'
    if v2.sha(fullpath)!=FULL_HASH or v2.sha(partialpath)!=PARTIAL_HASH:
        raise ValueError('Expected the verified December 4 full/partial locks; no model reselection is allowed')
    chain=policy.verify_chain(root);full=chain['lock'];partial=json.loads(partialpath.read_text())
    if full['primary_model']!='quadratic_coarse_mid__gram_equivariant':raise ValueError('Frozen primary changed')
    rows=[]
    for key in FULL_KEYS:
        config,workflow=route_config(key,fullpath);model=root/full['model_file']
        adapter.full_lock(config,model);adapter.required_levels(config)
        rows.append(dict(name=key,workflow=workflow,adapter=str(Path(adapter.__file__).resolve()),adapter_sha256=v2.sha(adapter.__file__),
            model_file=str(model),model_file_sha256=v2.sha(model),source_hashes=dependencies(root,full,fullpath),config=config,offline_evidence={}))
    for key in PARTIAL_KEYS:
        config=dict(api='locked_partial_route',family='shell3d',model_key=key,route_lock=str(partialpath),route_lock_sha256=v2.sha(partialpath))
        model=root/partial['model_file'];adapter.partial_lock(config,model);adapter.required_levels(config)
        deps=dependencies(root,partial,partialpath)
        deps.update(dependencies(root,full,fullpath))
        rows.append(dict(name=key,workflow='quadratic_coarse_mid',adapter=str(Path(adapter.__file__).resolve()),adapter_sha256=v2.sha(adapter.__file__),
            model_file=str(model),model_file_sha256=v2.sha(model),source_hashes=deps,config=config,offline_evidence={}))
    rows.append(dict(name='frozen_primary_policy',workflow=chain['pair'],adapter=str(Path(policy.__file__).resolve()),adapter_sha256=v2.sha(policy.__file__),
        model_file=str(chain['model_file']),model_file_sha256=v2.sha(chain['model_file']),
        source_hashes={**chain['paths'],**dependencies(root,full,fullpath)},config=dict(case_root=str(root)),offline_evidence={}))
    return dict(schema='complete-fem-inference-manifest-v1',models=rows,target=chain['target'],
        comparator_recipe='Fixed family list: all 12 full Q8-pair families, two P1 three-mesh controls, three P1 middle-fine controls, all 16 Q8-pair restricted routes, frozen primary policy. No accuracy or timing value selects this list.',
        models_fitted=0,model_archives_deserialized=False,query_labels_read=False,
        packaging_scope='Every model loads its original shared locked archive in a separate cold process. This includes archive-wide packaging overhead, not minimal individual-model deployment.',
        exclusions='Other P1 model routes and geometry-only correction receive no complete cost claim from this manifest.',
        offline_costs='Unknown; no timing extrapolation or zero-cost substitution. Restricted-label inference does not establish a three-RHS total development budget.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    content=build_manifest(a.root);a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as f:f.write(v2.encoded(content))
    Path(str(a.output)+'.sha256').write_text(v2.sha(a.output)+'\n')
    print(json.dumps(dict(manifest=str(a.output),models=len(content['models']),solver_launched=False,models_fitted=0,query_labels_read=False)))
if __name__=='__main__':main()
