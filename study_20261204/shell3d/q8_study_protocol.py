"""One explicit acquisition registry for the unfrozen Q8-target shell study."""
from pathlib import Path
import hashlib,json
PAIRS={'coarse_mid':('coarse','mid',.16,.08),
       'mid_fine':('mid','fine',.08,.04),
       'quadratic_coarse_mid':('quadratic_coarse','quadratic_mid',.16,.08)}
PARTIAL_PAIRS={name:values[:2] for name,values in PAIRS.items()}
REFERENCE_LEVEL='quadratic_reference'

def richardson_orders(pair):return (2,4) if pair=='quadratic_coarse_mid' else (2,)

def richardson_predictions(pair,low,anchor):
    """Fixed nominal-order continuum extrapolations using exactly two inputs."""
    from equivariant_models import contexts,reconstruct
    hl,hh=PAIRS[pair][2:];q=contexts(low,anchor);out={}
    for order in richardson_orders(pair):
        factor=hh**order/(hl**order-hh**order)
        out[pair+f'__Richardson_linear_p{order}']=anchor+factor*(anchor-low)
        out[pair+f'__Richardson_log_p{order}']=reconstruct(q,factor*q['D'])
    return out

def required_fe_levels(key):
    """Resolve stored full or explicit partial routes without target access."""
    if isinstance(key,dict):
        pair=key['pair'];family=key['family']
    else:
        pair,family=key.split('__',1)
    if pair=='geometry':return []
    if pair=='three_mesh':return ['coarse','mid','fine']
    if pair not in PAIRS:raise ValueError('Unknown acquisition pair: '+pair)
    values=list(PAIRS[pair][:2])
    if family.startswith('pinti_'):return values[1:]
    if REFERENCE_LEVEL in values:raise RuntimeError('The reference cannot be a prediction input')
    return values

def verify(root):
    path=Path(root)/'q8_pair_decision.json';raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    if Path(str(path)+'.sha256').read_text().strip()!=digest:raise RuntimeError('Q8-pair protocol seal changed')
    decision=json.loads(raw)
    if decision['reference_level']!=REFERENCE_LEVEL or decision['input_pairs']!={k:list(v) for k,v in PAIRS.items()}:
        raise RuntimeError('Acquisition pairs differ from pre-selection decision')
    if decision['model_selection_started'] or decision['final_test_labels_used']:raise RuntimeError('Pair decision was not pre-selection')
    if decision['q8_fixed_richardson_orders']!=[2,4]:raise RuntimeError('Fixed Q8 Richardson controls changed')
    if decision['primary_partial_automatically_selected'] is not False:raise RuntimeError('Partial study cannot silently become the primary')
    pairs=len(PAIRS);per_center=pairs*8*16+2*16;pinti=pairs*16
    response=2*(pairs*4*16+16);projected=2*(pairs*3*16+16)
    expected=dict(full_per_center=per_center,full_both_centers=2*per_center,pinti_tuned=pinti,
        full_total=2*per_center+pinti,full_distinct=2*per_center,partial_response=response,
        projected=projected,total_tuned=2*per_center+pinti+response+projected)
    if decision['trial_slots']!=expected:raise RuntimeError('Declared grid counts differ from the acquisition registry')
    return dict(path=path.name,sha256=digest,decision_utc=decision['decided_utc'])
