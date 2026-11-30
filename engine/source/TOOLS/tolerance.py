"""Independent numeric comparator, not a replacement for science/provenance gates."""
import math

def scalar(reference,fresh,kind,half_rounding=0.0):
    if isinstance(reference,bool) or isinstance(fresh,bool): raise ValueError('bool not a numeric result')
    r,f=float(reference),float(fresh)
    if not all(map(math.isfinite,(r,f,half_rounding))) or half_rounding<0: return 'FAIL_NONFINITE_OR_INVALID'
    if kind=='identity': return 'PASS_EXACT' if r==f and r.is_integer() else 'REVIEW_IDENTITY'
    if kind not in ('level','effect'): raise ValueError('explicit metric kind required')
    # half_rounding only for verified display-only authority, in same units.
    d=max(0.,abs(f-r)-half_rounding)
    if kind=='effect' and (r>0)!=(f>0) or kind=='effect' and (r<0)!=(f<0):
        return 'REVIEW_SIGN'
    if d<=1e-8: return 'PASS_STRICT_DIAGNOSTIC'
    if r==0 or (kind=='effect' and abs(r)<1e-4): return 'REVIEW_NEAR_ZERO'
    tol=abs(r)*(.001 if kind=='level' else .01)
    return 'PASS_GRADED_NUMERIC' if d<=tol else 'REVIEW_TOLERANCE'

def signclass(lo,hi):
    if not all(map(math.isfinite,(lo,hi))) or lo>hi: raise ValueError('invalid CI')
    return 'positive' if lo>0 else 'negative' if hi<0 else 'contains_zero'

def interval(ref,fresh,kind='effect',half_rounding=(0.,0.),same_draws=True,mc_compatible=None):
    if signclass(*ref)!=signclass(*fresh): return 'REVIEW_CI_INFERENCE'
    if not same_draws: return 'PASS_MC_COMPATIBLE' if mc_compatible is True else 'REVIEW_MC'
    x=[scalar(r,f,kind,h) for r,f,h in zip(ref,fresh,half_rounding)]
    return 'PASS_CI_NUMERIC' if all(v.startswith('PASS') for v in x) else 'REVIEW_CI_ENDPOINTS:'+';'.join(x)
