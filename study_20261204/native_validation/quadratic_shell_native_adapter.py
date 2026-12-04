"""Mixed-load SHELL281 adapter; leaves all data-generation sources unchanged.

The same elevated mesh and signed work-conjugate Q8 patch weights are used for
loading and observation. This adapter only adds retained result fields needed
for independent verification and native plots; it does not fit a model.
"""
from pathlib import Path
import importlib.util
import numpy as np


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class QuadraticShellAdapter:
    F = 1e4
    APDL_DIGITS = 14
    ELEMENT_TYPE = 'SHELL281'

    def __init__(self, source, quadratic_path, level_map=None):
        self.source = source
        self.qb = load_module(quadratic_path, 'native_q8_source')
        self.source_paths = [Path(source.__file__), Path(quadratic_path), Path(__file__)]
        self.level_map = dict(level_map or {})

    def mesh(self, geometry, level):
        return self.qb.mesh(geometry, self.level_map.get(level, level), '3d', self.source)

    def input_text(self, g, level, folder, tag, keep=False,
                   directions=('Y', 'Z'), combinations=None):
        if tuple(directions) != ('Y', 'Z'):
            raise ValueError('Six-port shell verification requires Y then Z ports')
        mapped = self.level_map.get(level, level)
        p, el, secs, w, ends, pin, md = self.mesh(g, level)
        # This prefix is verified byte for byte against qb.input_text. Build it
        # from this one mesh, so timed acquisition does not generate/validate
        # the same mesh twice. There is no cache across queries or workflows.
        q = ['/CLEAR,NOSTART', '*GET,tstart,ACTIVE,0,TIME,WALL', '/PREP7',
             'ET,1,SHELL281', 'KEYOPT,1,1,0', 'KEYOPT,1,4,0', 'KEYOPT,1,5,0', 'KEYOPT,1,8,2',
             'SECTYPE,1,SHELL', f'SECDATA,{g["tw"]:.12g},1,0,5', 'SECOFFSET,MID',
             'SECTYPE,2,SHELL', f'SECDATA,{g["tf"]:.12g},1,0,5', 'SECOFFSET,MID',
             'MP,EX,1,2e11', 'MP,PRXY,1,.3', 'TYPE,1', 'MAT,1']
        q += [f'N,{i},{x:.14g},{y:.14g},{z:.14g}' for i,(x,y,z) in enumerate(p,1)]
        for sec in np.unique(secs):
            q += [f'SECNUM,{sec}']
            q += ['E,'+','.join(map(str,e)) for e in el[secs==sec]]
        for i in ends:
            q += [f'D,{i},UY,0',f'D,{i},UZ,0']
        q += [f'D,{pin},UX,0','ALLSEL,ALL','FINISH']
        if keep:
            q += [f'SAVE,{tag},db']
        q += ['/SOLU', 'ANTYPE,STATIC', 'NLGEOM,OFF', 'EQSLV,SPARSE',
              'OUTRES,ALL,NONE', 'OUTRES,NSOL,ALL', 'OUTRES,RSOL,ALL']
        if keep:
            q += ['OUTRES,ALL,ALL']
        loads = np.eye(6) if combinations is None else np.asarray(combinations).reshape(-1, 6)
        for j, vec in enumerate(loads, 1):
            q += ['FDELE,ALL,ALL', 'KBC,1', f'TIME,{j}']
            for axis, direction in enumerate(directions):
                forces = vec[3*axis:3*axis+3] @ w
                q += [f'F,{i+1},F{direction},{self.F*v:.14g}'
                      for i, v in enumerate(forces) if abs(v) > 1e-14]
            q += ['SOLVE']
        q += ['FINISH', '/POST1', f'*CFOPEN,{tag},txt', f'*DIM,uv,ARRAY,{len(p)}']
        for j in range(1, len(loads)+1):
            q += [f'SET,{j},1']
            for axis, direction in enumerate(directions):
                q += [f'*VGET,uv(1),NODE,1,U,{direction}']
                for k in range(3):
                    key = f'q{3*axis+k+1}'
                    q += [key+'=0']
                    # Negative Q8 corner weights are essential, not discarded.
                    q += [f'{key}={key}+uv({i+1})*({v*1e9/self.F:.14g})'
                          for i, v in enumerate(w[k]) if abs(v) > 1e-14]
            for off in (0, 3):
                q += ['*VWRITE,'+','.join(f'q{i+1}' for i in range(off, off+3)),
                      '(3(1X,E24.15))']
        q += ['*CFCLOS', 'FINISH']
        if keep:
            q += [f'/COPY,batch,rst,,{tag},rst']
            np.savez_compressed(Path(folder)/(tag+'_mesh.npz'),nodes=p,elements=el,
                                sections=secs,weights=w,ends=ends,pin=pin)
        return q, dict(md, element_type=self.ELEMENT_TYPE, mesh_level=mapped)
