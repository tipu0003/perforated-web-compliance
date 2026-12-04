#!/usr/bin/env python3
"""Exact reviewed timing-runner profile for the unchanged release exporter.

Adds one path-and-content exception for a reviewed PowerShell reproduction runner.
Other .ps1 files remain forbidden. Does not execute PowerShell, FE, models or Git.
The manuscript submission ZIP is outside this research-repository profile.
"""
import hashlib
import importlib.util
from pathlib import Path

BASE_SHA256='8a9fe53afe026e436876c16edb92ed967e29b66f8d7f835d3460e4d19467cfb8'
PROFILE_PATH='verification/prepare_research_release_v3.py'
TIMING_PATH='timing_tools_20261204_v6/timing_commands.ps1'
TIMING_SHA256='298d91d919062b6eda3deb41a0e972278921da7e0bc6359504256c224cced4e4'
BASE_PATH=Path(__file__).with_name('prepare_research_release.py')
if hashlib.sha256(BASE_PATH.read_bytes()).hexdigest()!=BASE_SHA256:
    raise RuntimeError('The reviewed base exporter changed')
spec=importlib.util.spec_from_file_location('research_release_base_v1',BASE_PATH)
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
_original_scan=base.scan_file


def scan_profile_file(path,entry):
    if Path(path).suffix.lower()=='.ps1' or Path(entry['path']).suffix.lower()=='.ps1':
        base.require(entry['path']==TIMING_PATH,'Unreviewed PowerShell path')
        base.require(entry.get('sha256')==TIMING_SHA256 and base.sha256(path)==TIMING_SHA256,'PowerShell content differs from the exact reviewed runner')
        base.require(entry.get('category')=='source','Timing runner must be classified as source')
    return _original_scan(path,entry)


base.SUFFIXES.add('.ps1')
base.TEXT_SUFFIXES.add('.ps1')
base.scan_file=scan_profile_file
BaseAudit=base.Audit


class ProfileAudit(BaseAudit):
    def run(self):
        report=super().run()
        self.attempt('reviewed-timing-profile-included',lambda:base.require(
            self.hashes.get(PROFILE_PATH)==base.sha256(Path(__file__)) and self.entries.get(PROFILE_PATH,{}).get('category')=='verification',
            'The exact reviewed V3 exporter profile must be included at '+PROFILE_PATH))
        report['ready_for_final_export']=not self.errors
        report['exporter_profile']='v3-one-exact-timing-powershell-runner'
        report['powershell_exception']={'path':TIMING_PATH,'sha256':TIMING_SHA256,'executed_by_exporter':False}
        return report


base.Audit=ProfileAudit
_original_readme=base.make_readme


def make_profile_readme(recipe,report):
    value=_original_readme(recipe,report)
    original=next(e['path'] for e in recipe['files'] if e['sha256']==BASE_SHA256 and e['category']=='verification')
    old='python study_20261204/'+original+' verify --package study_20261204'
    new='python study_20261204/'+PROFILE_PATH+' verify --package study_20261204'
    base.require(old in value,'Expected verification command missing')
    value=value.replace(old,new)
    return value+'\nThe V3 verification profile permits only the exact reviewed `'+TIMING_PATH+'` reproduction runner; other PowerShell files are excluded. The exporter never executes that runner.\n'


base.make_readme=make_profile_readme
if __name__=='__main__':raise SystemExit(base.main())
