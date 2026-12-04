"""Reproduce manuscript diagrams and quantitative plots in a new workspace.

Copies only named source inputs into the original figure scripts' working
layout. No fitting, ANSYS execution or modification of published files occurs.
"""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--manifest',type=Path,help='Explicit candidate manifest for a pre-export reproduction check')
    a=p.parse_args(); root=a.package.resolve(); out=a.output.resolve()
    src=Path(__file__).resolve().parent
    if out.exists():raise ValueError('Choose a new output directory')
    if root==out or root in out.parents:raise ValueError('Keep outputs outside the archived package')
    manifest_path=a.manifest or root/'release_manifest.json'
    manifest=read(manifest_path)
    entries={x['path']:x['sha256'] for x in manifest['files']}
    copied=[]
    def copy(source,target):
        source=Path(source);target=Path(target)
        if root in source.parents:
            rel=source.relative_to(root).as_posix()
            if rel not in entries or sha(source)!=entries[rel]:raise ValueError('Published input differs: '+rel)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        if sha(source)!=sha(target):raise ValueError('Copy mismatch')
        copied.append(dict(source=str(source),target=str(target.relative_to(out)),sha256=sha(source)))
    out.mkdir()
    for f in (src/'original_scripts').glob('*.py'):copy(f,out/f.name)
    for family,folder in [('continuum2d','continuum2d/confirmed'),('shell3d','shell3d')]:
        if family=='continuum2d':
            for name in ['campaign_designs_v2.json','test_evaluation/predictions.npz','test_evaluation/metrics.csv','test_evaluation/evaluation_report.json','test/records.json','reference_audit/records.json']:
                copy(root/family/name,out/folder/name)
        else:copy(root/family/'designs_locked_v2.json',out/folder/'designs_locked_v2.json')
    for name in ['records.json','reviewed_acceptance.json']:
        copy(root/'quadratic_baseline/q8_2d_classical_test_reviewed'/name,out/'q8_2d_reviewed'/name)
    copy(src/'all_models_confirmed_summary.csv',out/'figures_2d_draft/all_models_confirmed_summary.csv')
    for name in ['continuum_fem.py','continuum_campaign.py','equivariant_models.py','gram_equivariant.py']:
        copy(root/'continuum2d'/name,out/name)
    copy(root/'shell3d/run_shell.py',out/'shell3d/run_shell.py')
    copy(root/'quadratic_baseline/quadratic_baseline.py',out/'quadratic_baseline.py')
    td='complete_timing_20261204_v8'
    for name in ['plane/benchmark_plan.json','plane/summary.json','shell/benchmark_plan.json','shell/summary.json','shell_policy_completion/benchmark_plan.json','shell_policy_completion/summary.json','shell_timing_performance_warning_review_v1.json','final_timing_analysis_v1/timing_summary_all_methods.csv']:
        copy(root/td/name,out/'completed_timing_received'/td/name)
    (out/'manuscript_assembly_v5').mkdir()
    mesh=read(src/'development_operators.json')
    for value in mesh.values():
        source=root/Path(value['source'].replace('\\','/'))
        if sha(source)!=value['source_sha256']:raise ValueError('Development source changed')
        records={(r['id'],r['level']):r for r in read(source)}
        if not all(records[(r['id'],r['level'])]==r for r in value['records']):raise ValueError('Development subset changed')
    copy(src/'development_operators.json',out/'mesh/development_operators.json')
    copy(src/'original_scripts/build_development_convergence.py',out/'mesh/build_development_convergence.py')
    env=os.environ.copy()
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[k]='1'
    env['PYTHONDONTWRITEBYTECODE']='1'
    def run(name,*args):
        subprocess.run([sys.executable,str(out/name),*map(str,args)],cwd=out,env=env,check=True)
    run('build_original_method_schematics.py')
    run('build_2d_q8_comparison.py')
    run('build_final_cost_section.py')
    run('mesh/build_development_convergence.py')
    run('prepare_shell_figure_inputs.py','--root',root/'shell3d','--review',root/'shell3d/independent_confirmation_review.json','--output',out/'shell_figure_inputs.json')
    run('build_confirmed_shell_figures.py','--manifest',out/'shell_figure_inputs.json','--output',out/'shell_figures')
    report=dict(status='passed',source_copies=copied,models_fitted=0,solver_launches=0,manifest_sha256=sha(manifest_path),
                packages={'python':sys.version},notes='Original figure programs run unchanged. PDF metadata and renderer versions can change byte hashes; the analytical tables and underlying data remain authoritative.')
    (out/'figure_reproduction_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'copied_files':len(copied),'output':str(out)}))
if __name__=='__main__':main()
