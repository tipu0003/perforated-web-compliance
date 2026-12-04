param(
  [Parameter(Mandatory=$true)][ValidateSet('prepare','plane','shell','fallbacks','audit-plane','audit-shell')][string]$Stage,
  [string]$Project='E:\FEM_ML_Q1_Extension_20261204',
  [string]$RunRoot='E:\FEM_ML_Q1_Extension_20261204\complete_timing_20261204_v6'
)
$ErrorActionPreference='Stop'
$Py='C:\Program Files\Python312\python.exe'
$Ansys='C:\Program Files\ANSYS Inc\v241\ansys\bin\winx64\ANSYS241.exe'
$Tools=$PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE='1'
foreach($v in @('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS')){[Environment]::SetEnvironmentVariable($v,'1','Process')}
function Invoke-Checked([string[]]$Arguments){ & $Py @Arguments; if($LASTEXITCODE -ne 0){throw "Timing command failed with exit $LASTEXITCODE. Preserve this output; do not retry a failed measurement."} }
$Manifest=Get-Content -LiteralPath (Join-Path $Tools 'deployment_file_manifest.json') -Raw | ConvertFrom-Json
foreach($item in $Manifest.files){
  $p=Join-Path $Tools $item.path
  if((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower() -ne $item.sha256){throw "Deployed file hash differs: $p"}
}
foreach($name in @('port_transfer_experiment.py','partial_response_experiment.py')){
  $a=Join-Path $Tools $name;$b=Join-Path (Join-Path $Project 'shell3d') $name
  if((Get-FileHash -LiteralPath $a).Hash -ne (Get-FileHash -LiteralPath $b).Hash){throw "Timing copy differs from current frozen shell source: $name"}
}
$PlaneArgs=@((Join-Path $Tools 'benchmark_plane_q8_workflows.py'),'--ledger',(Join-Path $Project 'continuum2d\campaign_designs_v2.json'),'--source',(Join-Path $Project 'continuum2d\continuum_fem.py'),'--quadratic-source',(Join-Path $Project 'quadratic_baseline\quadratic_baseline.py'),'--q8-adapter',(Join-Path $Tools 'quadratic_plane_timing_adapter.py'),'--anchor-plan',(Join-Path $RunRoot 'plane_anchor\benchmark_plan.json'),'--inference-manifest',(Join-Path $RunRoot 'plane_inference_manifest.json'),'--output',(Join-Path $RunRoot 'plane'),'--ansys',$Ansys)
$ShellArgs=@((Join-Path $Tools 'benchmark_complete_workflows_v3.py'),'--family','shell3d','--ledger',(Join-Path $Project 'shell3d\designs_locked_v2.json'),'--source',(Join-Path $Project 'shell3d\run_shell.py'),'--quadratic-source',(Join-Path $Project 'quadratic_baseline\quadratic_baseline.py'),'--q8-adapter',(Join-Path $Tools 'quadratic_shell_native_adapter.py'),'--q8-decision',(Join-Path $Project 'quadratic_baseline\target_decision.json'),'--decision-validator',(Join-Path $Project 'quadratic_baseline\quadratic_campaign_v2.py'),'--anchor-plan',(Join-Path $RunRoot 'shell_anchor\benchmark_plan.json'),'--inference-manifest',(Join-Path $RunRoot 'shell_inference_manifest.json'),'--output',(Join-Path $RunRoot 'shell'),'--ansys',$Ansys)
if($Stage -eq 'prepare'){
  if(Test-Path -LiteralPath $RunRoot){throw 'Use a fresh RunRoot for preparation; preserve earlier plans and evidence.'}
  New-Item -ItemType Directory -Path $RunRoot | Out-Null
  Invoke-Checked -Arguments @((Join-Path $Tools 'prepare_plane_timing_manifest.py'),'--root',(Join-Path $Project 'continuum2d'),'--output',(Join-Path $RunRoot 'plane_inference_manifest.json'))
  Invoke-Checked -Arguments @((Join-Path $Tools 'prepare_shell_timing_manifest.py'),'--root',(Join-Path $Project 'shell3d'),'--output',(Join-Path $RunRoot 'shell_inference_manifest.json'))
  Invoke-Checked -Arguments @((Join-Path $Tools 'benchmark_complete_workflows.py'),'--family','2d','--ledger',(Join-Path $Project 'continuum2d\campaign_designs_v2.json'),'--source',(Join-Path $Project 'continuum2d\continuum_fem.py'),'--output',(Join-Path $RunRoot 'plane_anchor'))
  Invoke-Checked -Arguments @((Join-Path $Tools 'benchmark_complete_workflows.py'),'--family','shell3d','--ledger',(Join-Path $Project 'shell3d\designs_locked_v2.json'),'--source',(Join-Path $Project 'shell3d\run_shell.py'),'--output',(Join-Path $RunRoot 'shell_anchor'))
  Invoke-Checked -Arguments $PlaneArgs
  Invoke-Checked -Arguments $ShellArgs
  Write-Output 'Prepared immutable manifests and plans. No solver or model fit launched.'
} elseif($Stage -eq 'plane'){Invoke-Checked -Arguments ($PlaneArgs+@('--run'))
} elseif($Stage -eq 'shell'){Invoke-Checked -Arguments ($ShellArgs+@('--run'))
} elseif($Stage -eq 'fallbacks'){
  $a=@((Join-Path $Tools 'benchmark_policy_fallbacks_v3.py'),'--benchmark',(Join-Path $RunRoot 'shell'),'--output',(Join-Path $RunRoot 'shell_policy_completion'),'--ansys',$Ansys)
  Invoke-Checked -Arguments $a
  Invoke-Checked -Arguments ($a+@('--run'))
} else {
  $family=if($Stage -eq 'audit-plane'){'plane'}else{'shell'}
  Invoke-Checked -Arguments @((Join-Path $Tools 'audit_complete_timing_evidence.py'),'--root',(Join-Path $RunRoot $family),'--output',(Join-Path $RunRoot ($family+'_evidence_audit.json')))
}
