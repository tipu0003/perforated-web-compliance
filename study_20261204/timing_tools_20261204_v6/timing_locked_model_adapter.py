"""Inference-only adapter for the existing frozen full/partial-response models.

Reads the explicitly supplied trusted joblib artifact and freshly acquired FEM
records only. It never opens development/calibration/test labels or refits.
Geometry feature definitions exactly match the frozen selection implementations.
"""
import numpy as np
import joblib


def geometry_features(geometries, family):
    x0 = np.array([[g['L'], g['cx']/g['L'], g['ry'], g['rx']/g['ry'], g['cy']]
                   for g in geometries])
    if family == 'shell3d':
        return np.c_[x0, np.array([[g['B'], g['tw'], g['tf']] for g in geometries])]
    if family != '2d':
        raise ValueError('Expected family 2d or shell3d')
    ry, rx, cy = x0[:, 2], x0[:, 2]*x0[:, 3], x0[:, 4]
    top, bottom = .5-ry-cy, .5-ry+cy
    if np.any(top <= 0) or np.any(bottom <= 0):
        raise ValueError('Invalid ligament geometry')
    return np.c_[x0, np.log(top), np.log(bottom), np.log1p(rx/top), np.log1p(rx/bottom),
                 abs(x0[:, 1]-.25), abs(x0[:, 1]-.5), abs(x0[:, 1]-.75)]


def predict(model_file, records, geometries, config):
    ids = [g['id'] for g in geometries]
    if len(set(ids)) != len(ids) or any(g.get('split') != 'selection' for g in geometries):
        raise ValueError('Timing uses the fixed selection geometries only')
    by = {}
    for record in records:
        key = (record['id'], record['level'])
        if key in by or record['id'] not in ids or 'C' not in record:
            raise ValueError('Duplicate, unexpected or partial input operator')
        by[key] = record['C']
    matrices = lambda level: np.asarray([by[gid, level] for gid in ids])
    stored = joblib.load(model_file)
    model = stored[config['model_key']] if isinstance(stored, dict) else stored
    api = config['api']
    if api == 'one_anchor_graph':
        anchor = config['anchor']
        if anchor not in ['mid', 'fine'] or {r['level'] for r in records} != {anchor}:
            raise ValueError('Graph timing requires exactly one declared anchor mesh')
        result = model.predict(None, matrices(anchor), None)
        return {'C': result, 'metadata': {'batch_dependent': True, 'anchor_level': anchor,
                'labeled_training_nodes': len(model.training_low_), 'query_nodes': len(ids),
                'query_cohort_ids': ids, 'graph_rebuilt_for_this_cohort': True,
                'accuracy_cohort_equivalence_assumed': False}}
    x = geometry_features(geometries, config['family'])
    if api == 'full_three_mesh':
        return model.predict(matrices('coarse'), matrices('mid'), matrices('fine'), x)
    lo, hi = {'coarse_mid': ('coarse', 'mid'), 'mid_fine': ('mid', 'fine')}[config.get('pair', 'coarse_mid')]
    if api == 'full_two_mesh':
        kw = {'gram': np.eye(6 if config['family']=='shell3d' else 3)} if config.get('explicit_gram') else {}
        return model.predict(matrices(lo), matrices(hi), x, **kw)
    if api == 'partial_two_mesh':
        return model.predict(matrices(lo), matrices(hi), x, gram=np.eye(6))
    if api == 'partial_three_mesh':
        return model.predict(matrices('coarse'), matrices('fine'), x, gram=np.eye(6), middle=matrices('mid'))
    raise ValueError('Unknown frozen-model inference API')
