"""Derived timing analysis; input archives are read-only."""
from pathlib import Path
import json, csv, hashlib, statistics as st, math, html
from datetime import datetime, timezone

ROOT=Path(r"E:\FEM_ML_Q1_Extension_20261204")
R=ROOT/"complete_timing_20261204_v8"
OUT=R/"final_timing_analysis_v1"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text(encoding="utf-8-sig"))
def req(ok,msg):
    if not ok: raise RuntimeError(msg)
audit=load(R/"shell_evidence_audit.json")
review=load(R/"shell_timing_performance_warning_review_v1.json")
req(audit["status"]=="REVIEW_REQUIRED_LITERAL_WARNINGS","Original shell audit state changed")
req(review["status"]=="REVIEWED_PERFORMANCE_WARNINGS_RETAINED","Missing separate review")
req(review["original_audit_sha256"]==sha(R/"shell_evidence_audit.json"),"Audit hash mismatch")
req(review["shell_summary_sha256"]==sha(R/"shell"/"summary.json"),"Shell evidence changed")
req(len(review["records"])==18 and all(sha(Path(x["log"]))==x["sha256"] for x in review["records"]),"Warning evidence changed")
req(load(R/"plane_evidence_audit.json")["status"]=="PASS","Plane audit failed")
P={}
S={}
for fam,n in [("plane",120),("shell",165)]:
    folder=R/fam
    p=load(folder/"benchmark_plan.json")
    s=load(folder/"summary.json")
    req(s["plan_sha256"]==sha(folder/"benchmark_plan.json"),"Plan seal mismatch")
    req(s["status"]=="complete" and len(s["jobs"])==len(p["jobs"])==n,"Incomplete campaign")
    refs={j["index"]:j for j in p["jobs"]}
    req(len(refs)==n and len({j["index"] for j in s["jobs"]})==n,"Duplicate job IDs")
    for j in s["jobs"]:
        req(j["status"]=="complete" and j["requested_records"]==j["successful_records"] and not j["failures"],"Incomplete job")
        req(all(j[k]==refs[j["index"]][k] for k in ("mode","workflow","repetition","geometry_ids","acquisition")),"Job identity mismatch")
    P[fam],S[fam]=p,s

def cohort(j): return (j["mode"],j["repetition"],tuple(j["geometry_ids"]))
rows=[]
def add(fam,name,kind,j,ref,acq,inf,finish=0.0,tolerance="",fallback=""):
    total=acq+inf+finish
    req(total>0 and math.isfinite(total),"Invalid total")
    rows.append(dict(family=fam,method=name,kind=kind,workflow=j["workflow"],mode=j["mode"],repetition=j["repetition"],geometry_ids=";".join(j["geometry_ids"]),n_geometries=len(j["geometry_ids"]),tolerance=tolerance,fallback_count=fallback,acquisition_s=acq,inference_s=inf,completion_s=finish,total_s=total,reference_s=ref,paired_reference_over_total=ref/total))
for fam,s in S.items():
    refs={cohort(j):j["fem_workflow_wall_seconds"] for j in s["jobs"] if j["workflow"]=="referenceonly"}
    req(len(refs)==15,"Unexpected matched reference sample size")
    for j in s["jobs"]:
        reference=refs[cohort(j)]
        acq=j["fem_workflow_wall_seconds"]
        add(fam,j["workflow"],"FEM acquisition",j,reference,acq,0.0)
        for name,inf in j.get("inference",{}).items():
            if name=="frozen_primary_policy": continue
            add(fam,name,"ML acquisition + inference",j,reference,acq,inf["complete_inference_wall_seconds"])
folder=R/"shell_policy_completion"
pp=load(folder/"benchmark_plan.json")
ps=load(folder/"summary.json")
req(ps["status"]=="complete" and ps["plan_sha256"]==sha(folder/"benchmark_plan.json"),"Policy completion invalid")
req(len(pp["tasks"])==len(ps["tasks"])==60,"Policy task count mismatch")
req(len({x["index"] for x in ps["tasks"]})==60,"Duplicate policy task")
for a,b in zip(pp["tasks"],ps["tasks"]):
    req(a["index"]==b["index"] and b["status"]=="complete" and a["geometry_ids"]==b["geometry_ids"] and a["accepted"]==b["accepted"] and a["rejected_ids"]==b["rejected_ids"] and a["tolerance"]==b["tolerance"],"Policy task mismatch")
    req(b["fallback_count"]==len(a["rejected_ids"]) and b["fallback_count"]==0,"Unexpected fallback")
    j=dict(workflow="quadratic_coarse_mid",mode=b["mode"],repetition=b["repetition"],geometry_ids=b["geometry_ids"])
    add("shell","frozen_primary_policy","Measured sequential policy components",j,b["direct_reference_wall_seconds"],b["input_workflow_wall_seconds"],b["policy_inference_wall_seconds"],b["policy_completion_wall_seconds"],b["tolerance"],b["fallback_count"])
    req(math.isclose(rows[-1]["total_s"],b["complete_composed_policy_wall_seconds"],rel_tol=1e-10) and math.isclose(rows[-1]["paired_reference_over_total"],b["direct_reference_to_policy_time_ratio"],rel_tol=1e-10),"Policy timing composition mismatch")

groups={}
for x in rows:
    key=(x["family"],x["method"],x["kind"],x["mode"],x["tolerance"])
    groups.setdefault(key,[]).append(x)
stats=[]
for key,rs in groups.items():
    fam,name,kind,mode,tol=key
    req(len(rs)==(3 if mode=="batch" else 12),"Unexpected number of timing replicates")
    speed=[r["paired_reference_over_total"] for r in rs]
    stats.append(dict(family=fam,method=name,kind=kind,mode=mode,tolerance=tol,n=len(rs),median_reference_s=st.median(r["reference_s"] for r in rs),median_acquisition_s=st.median(r["acquisition_s"] for r in rs),median_inference_s=st.median(r["inference_s"] for r in rs),median_completion_s=st.median(r["completion_s"] for r in rs),median_total_s=st.median(r["total_s"] for r in rs),median_paired_speed_ratio=st.median(speed),min_paired_speed_ratio=min(speed),max_paired_speed_ratio=max(speed),offline_amortization="not established"))
stats.sort(key=lambda x:(x["family"],x["method"],x["mode"],str(x["tolerance"])))
OUT.mkdir(exist_ok=False)
for file,data in [("paired_timing_measurements.csv",rows),("timing_summary_all_methods.csv",stats)]:
    with (OUT/file).open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
labels={
 ("plane","gram"):"2D Gram",
 ("plane","full_packed"):"2D packed KRR",
 ("shell","quadratic_coarse_mid__gram_equivariant"):"3D Gram",
 ("shell","quadratic_coarse_mid__packed_full_log_krr"):"3D packed KRR",
 ("shell","frozen_primary_policy"):"3D risk policy"
}
selected=[x for x in stats if (x["family"],x["method"]) in labels and (x["method"]!="frozen_primary_policy" or x["tolerance"]==.0025)]
for x in selected: x["display_name"]=labels[(x["family"],x["method"])]
scopes=[
"Ratios use matched measured direct-reference wall time divided by complete acquisition plus inference (plus policy completion where applicable). Each ratio is computed before taking the median.",
"2D direct reference: PLANE182 refined_reference. 3D direct reference: SHELL281 fine. Batch = three repetitions of 16 selection geometries; single = four fixed geometries, each repeated three times.",
"All five affected 3D batch jobs and all 18 performance warning logs are retained. Timing ratios are hardware- and protocol-specific, may reflect memory/I/O behavior, and are not accuracy-matched superiority claims.",
"Timing cohorts are selection geometries, not independent accuracy-test cases. Policy cost is measured sequential component composition, not a single monolithic invocation. All 60 policy tasks required zero additional FE solves; no extrapolation to rejected or OOD cases.",
"Offline training and full data-generation amortization are not established here. Partial-response acquisition is not automatically half total cost."
]
report=dict(created_utc=datetime.now(timezone.utc).isoformat(),status="DERIVED_TIMING_ANALYSIS_COMPLETE_WITH_RETAINED_PERFORMANCE_WARNINGS",plane_jobs=120,shell_jobs=165,policy_tasks=60,policy_fallback_solves=0,warning_logs=18,warning_affected_jobs=5,original_automated_shell_audit=audit["status"],summary_rows=len(stats),paired_rows=len(rows),selected=selected,limitations=scopes,source_hashes={str(p.relative_to(R)):sha(p) for p in [R/"plane"/"benchmark_plan.json",R/"plane"/"summary.json",R/"plane_evidence_audit.json",R/"shell"/"benchmark_plan.json",R/"shell"/"summary.json",R/"shell_evidence_audit.json",R/"shell_timing_performance_warning_review_v1.json",folder/"benchmark_plan.json",folder/"summary.json"]})
(OUT/"timing_analysis_manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
plot_files=[]
plot_error=None
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
    ordered=list(labels.values())
    for mode in ("batch","single"):
        data=[next(x for x in selected if x["display_name"]==name and x["mode"]==mode) for name in ordered]
        y=np.arange(len(data))
        speed=np.array([x["median_paired_speed_ratio"] for x in data])
        lower=np.array([x["min_paired_speed_ratio"] for x in data])
        upper=np.array([x["max_paired_speed_ratio"] for x in data])
        fig,ax=plt.subplots(figsize=(7.4,3.5))
        ax.errorbar(speed,y,xerr=[speed-lower,upper-speed],fmt="o",capsize=3)
        ax.axvline(1,color="0.4",linestyle="--",linewidth=1)
        ax.set_yticks(y,ordered);ax.invert_yaxis();ax.grid(axis="x",alpha=.25)
        ax.set_xlabel("Matched direct-reference / complete online wall time")
        ax.set_title(("16-geometry batch" if mode=="batch" else "Single-query")+" timing: median and observed range")
        fig.tight_layout()
        for ext in ("png","svg"):
            name=f"{mode}_paired_speed_ratios.{ext}"
            fig.savefig(OUT/name,dpi=600,bbox_inches="tight")
            plot_files.append(name)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(7.4,3.5))
        totals=[x["median_total_s"] for x in data]
        refs=[x["median_reference_s"] for x in data]
        ax.barh(y-.18,refs,.34,label="Direct reference")
        ax.barh(y+.18,totals,.34,label="Complete online workflow")
        ax.set_yticks(y,ordered);ax.invert_yaxis();ax.grid(axis="x",alpha=.2)
        ax.set_xlabel("Median measured wall time (s)")
        ax.set_title(("16-geometry batch" if mode=="batch" else "Single-query")+" wall time")
        ax.legend(frameon=False,loc="best");fig.tight_layout()
        for ext in ("png","svg"):
            name=f"{mode}_wall_time.{ext}"
            fig.savefig(OUT/name,dpi=600,bbox_inches="tight")
            plot_files.append(name)
        plt.close(fig)
except Exception as e:
    plot_error=repr(e)
def fmt(x): return f"{x:.3f}"
table=[]
for mode in ("batch","single"):
    for name in labels.values():
        x=next(y for y in selected if y["mode"]==mode and y["display_name"]==name)
        table.append("<tr>"+"".join("<td>"+html.escape(str(v))+"</td>" for v in [name,mode,x["n"],fmt(x["median_reference_s"]),fmt(x["median_total_s"]),fmt(x["median_paired_speed_ratio"]),fmt(x["min_paired_speed_ratio"])+"–"+fmt(x["max_paired_speed_ratio"])])+"</tr>")
images="".join(f'<figure><a href="{name}"><img src="{name}" alt="{name}"></a><figcaption>{html.escape(name)}</figcaption></figure>' for name in plot_files if name.endswith(".png"))
page="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>FEM-ML | Final timing evidence</title><style>body{font:15px/1.5 system-ui,Segoe UI,sans-serif;max-width:1100px;margin:35px auto;padding:0 20px;color:#172b3b}h1{font-size:30px}h2{font-size:21px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:9px;text-align:right;border-bottom:1px solid #dbe2e9}td:first-child,th:first-child{text-align:left}th{background:#edf3f7}figure{margin:12px 0}img{max-width:100%}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px}a{color:#14685c}li{margin:7px 0}</style></head><body><h1>FEM-ML computational timing evidence</h1><p>120 completed 2D jobs, 165 completed 3D jobs, 60 completed policy tasks. Original automated audit preserved; 18 post-summary performance warnings independently reviewed and retained.</p><h2>Matched timing comparisons</h2><table><tr><th>Method</th><th>Mode</th><th>n</th><th>Reference (s)</th><th>Online (s)</th><th>Median ratio</th><th>Observed range</th></tr>"""+ "".join(table)+"""</table><p>A ratio above 1 means the online workflow is faster than the stated numerical reference; ratios below 1 mean slower. Ratios are not universal speedup guarantees.</p><h2>Plots</h2><div class="grid">"""+images+"""</div><h2>Scope and limitations</h2><ul>"""+ "".join("<li>"+html.escape(x)+"</li>" for x in scopes)+"""</ul><p><a href="paired_timing_measurements.csv">Paired measurements</a> | <a href="timing_summary_all_methods.csv">All methods summary</a> | <a href="timing_analysis_manifest.json">Evidence manifest</a></p></body></html>"""
(OUT/"FEM_Timing_Results.html").write_text(page,encoding="utf-8")
report["plot_files"]=plot_files
report["plot_error"]=plot_error
report["derived_artifact_sha256"]={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!="timing_analysis_manifest.json"}
(OUT/"timing_analysis_manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
print(json.dumps({"folder":str(OUT),"paired_rows":len(rows),"summary_rows":len(stats),"plot_files":plot_files,"plot_error":plot_error,"selected":selected},indent=2))
