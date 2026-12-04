"""V2 timing bridge for the unchanged PLANE183 generator.

Q8 uses positive FY and positive work-conjugate observation. The Q4 source uses
negative FY and negative observation; their compliance coordinates are equal.
This bridge compares operators and makes no field-sign equivalence claim.
"""
from pathlib import Path
import importlib.util

class QuadraticPlaneAdapter:
    def __init__(self,source,quadratic_path):
        self.source=source
        spec=importlib.util.spec_from_file_location('plane_timing_quadratic_source',Path(quadratic_path))
        self.quadratic=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.quadratic)
    def inp(self,geometry,level,folder,tag,keep=False):
        if keep:raise ValueError('Timing does not retain auxiliary mesh archives')
        if level not in ('coarse','mid'):raise ValueError('Only the two fixed PLANE183 controls are permitted')
        lines,metadata=self.quadratic.input_text(geometry,level,'2d',self.source,tag,Path(folder),keep_mesh=False)
        if sum(line.strip().upper()=='SOLVE' for line in lines)!=3:raise ValueError('Plane control must solve exactly three basis loads')
        return lines,metadata

# The unchanged V2 worker looks up this constructor name before dispatching to
# inp() for family='2d'. This alias changes no shell or FE source implementation.
QuadraticShellAdapter=QuadraticPlaneAdapter
