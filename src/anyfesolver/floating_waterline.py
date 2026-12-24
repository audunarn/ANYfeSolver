"""Phase-consistent relative waterline on a finite, continuous time interval.

The amplitude sum is diagnostic only. Admission bounds the interpolation error
between evaluation times by max|r''| h**2/8, so output sampling cannot conceal a
crest. No hydrodynamic solve, geometry inference or pressure correction occurs.
"""
from __future__ import annotations

from decimal import Decimal
import math
import numbers
import numpy as np
from .floating_response import FloatingResponseError, rigid_motion_world

CRITERION = 'saved-realization-continuous-waterline-v2'
DEFAULT_EXTREMA_ERROR_M = 1.e-3
DEFAULT_MAX_SAMPLES = 262145
# No input may be larger than this. No product below can then overflow, and what
# products lose by underflow stays far below UNDERFLOW_ALLOWANCE per component:
# at most 5e-324 * 1e82 (motion, lever arm, amplitude) * 4e40 (time step squared).
LARGEST_INPUT = 1.e20
UNDERFLOW_ALLOWANCE = 1.e-150
ADMISSION_SETTINGS_KEY = f'{CRITERION}:{DEFAULT_EXTREMA_ERROR_M}:{DEFAULT_MAX_SAMPLES}'


class WaterlineCancelled(FloatingResponseError):
    """Cooperative cancellation, distinct from a physical admission refusal."""


def _plain(value):
    """Whether ``value`` holds only numbers, lists, tuples and arrays, and nothing masked."""
    if isinstance(value,np.ma.MaskedArray) and np.ma.is_masked(value):return False
    if isinstance(value,np.ndarray):return value.dtype.kind!='O' or all(map(_plain,value.flat))
    if isinstance(value,(list,tuple)):return all(map(_plain,value))
    return isinstance(value,(numbers.Number,np.generic))


def _keeps_subnormals():
    """Whether this thread's arithmetic keeps subnormal numbers instead of reading them as zero."""
    return bool(np.array([1e-40],dtype=np.float32).astype(float)[0]!=0
                and (np.array([5e-324])*np.array([1.]))[0]!=0)


def _numbers(value, name, kind=float):
    """``value`` as an array of real (or complex) numbers; nothing is dropped or guessed."""
    try:
        if not _plain(value):raise TypeError('masked entries or an unknown container')
        array=np.asarray(value)
        if array.dtype.kind=='O':
            wanted=(numbers.Real if kind is float else numbers.Complex,Decimal)
            if not all(isinstance(item,wanted) and not isinstance(item,(bool,np.bool_)) for item in array.flat):
                raise TypeError('entries that are not numbers')
            array=np.asarray(value,dtype=kind)
        if array.dtype.kind not in ('fiu' if kind is float else 'fiuc'):
            raise TypeError(f'dtype {array.dtype}')
        array=array.astype(kind)
    except (TypeError,ValueError,OverflowError) as error:
        raise FloatingResponseError(f'waterline {name} must be {"real" if kind is float else "complex"} numbers') from error
    if np.any(np.isfinite(array)&(np.abs(array)>LARGEST_INPUT)):
        raise FloatingResponseError(f'waterline {name} is larger than {LARGEST_INPUT:g}')
    return array


def _relative_rounding(E, P, cg, Q, H):
    """Bound the rounding error of ``eta - dz``, also when the two nearly cancel.

    It follows the size of the terms in ``dz = (Q t)_z + ((Q theta) x (P - cg))_z``,
    not the size of the difference. Each term passes through fewer than 16 roundings.
    """
    t=np.abs(H[:,:3])@np.abs(Q).T; theta=np.abs(H[:,3:])@np.abs(Q).T
    arm=np.abs(P)+np.abs(cg)
    size=np.abs(E)+t[:,2:3]+theta[:,0:1]*arm[:,1]+theta[:,1:2]*arm[:,0]
    return 32*np.finfo(float).eps*size


@np.errstate(over='ignore',under='ignore')
def relative_waterline_history(eta_total, points_world, cg_world, Q0, Hq, amplitudes,
                               omegas, phases, times, *, clearance,
                               extrema_error_m=DEFAULT_EXTREMA_ERROR_M, max_samples=DEFAULT_MAX_SAMPLES, cancel=None):
    """Bound extrema of eta-dz over [times[0], times[-1]], with absolute saved phases.

    ``clearance`` is a positive scalar or one value per waterline evaluation
    point, applied to both rise and fall. It is supplied by the geometry owner;
    this routine does not reinterpret it. A sampled violation refuses; an
    unresolved continuous bound also refuses. Reported times/positions locate
    observed extrema, with the explicit error bound in metres.
    """
    if not _keeps_subnormals():
        raise FloatingResponseError('waterline history needs arithmetic that keeps subnormal numbers')
    E=_numbers(eta_total,'eta_total',complex); H=_numbers(Hq,'Hq',complex)
    P=_numbers(points_world,'points_world'); cg=_numbers(cg_world,'cg_world'); Q=_numbers(Q0,'Q0')
    a=_numbers(amplitudes,'amplitudes'); w=_numbers(omegas,'omegas')
    phase=_numbers(phases,'phases'); t=_numbers(times,'times')
    if (a.ndim!=1 or a.size==0 or w.shape!=a.shape or phase.shape!=a.shape
            or E.ndim!=2 or E.shape[0]!=a.size or E.shape[1]==0
            or H.shape!=(a.size,6) or P.shape!=(E.shape[1],3) or cg.shape!=(3,)):
        raise FloatingResponseError('waterline history array shapes disagree or are empty')
    if (not all(np.isfinite(v).all() for v in (E,H,P,a,w,phase,t))
            or np.any(a<0) or np.any(w<=0) or t.ndim!=1 or not t.size or np.any(np.diff(t)<=0)):
        raise FloatingResponseError('waterline history needs finite arrays, positive frequencies, nonnegative amplitudes and increasing times')
    c=_numbers(clearance,'clearance')
    if c.ndim==0:c=np.full(E.shape[1],float(c))
    if c.shape!=(E.shape[1],) or not np.isfinite(c).all() or np.any(c<=0):
        raise FloatingResponseError('waterline clearance must be positive finite per point or scalar')
    resolution=_numbers(extrema_error_m,'extrema_error_m')
    if (resolution.ndim or not np.isfinite(resolution) or resolution<=0 or isinstance(max_samples,bool)
            or not isinstance(max_samples,(int,np.integer)) or max_samples<2):
        raise FloatingResponseError('invalid waterline extrema resolution budget')
    extrema_error_m=float(resolution)
    def checkpoint():
        if cancel is not None and cancel():raise WaterlineCancelled('waterline history cancelled')
    checkpoint()
    relative=E-np.stack([rigid_motion_world(P,cg,Q,h)['displacement'][:,2] for h in H])
    if not np.isfinite(relative).all():
        raise FloatingResponseError('waterline motion reference must be finite')
    coefficients=a[:,None]*relative
    amplitude_bound=np.abs(coefficients).sum(axis=0)
    curvature=(w[:,None]**2*np.abs(coefficients)).sum(axis=0)
    if not np.isfinite(amplitude_bound).all() or not np.isfinite(curvature).all():
        raise FloatingResponseError('waterline amplitude/curvature must be finite')
    # Bound arithmetic/phase argument roundoff conservatively. In particular,
    # large finite absolute timestamps must not masquerade as a fine time grid.
    eps=np.finfo(float).eps
    roundoff=32*eps*((1+np.abs(phase)+w*max(abs(t[0]),abs(t[-1])))[:,None]*np.abs(coefficients)).sum(axis=0)
    roundoff+=8*eps*a.size*amplitude_bound
    # The wave and hull motions may nearly cancel; their own rounding does not.
    roundoff+=(a[:,None]*_relative_rounding(E,P,cg,Q,H)).sum(axis=0)
    roundoff+=UNDERFLOW_ALLOWANCE*a.size
    if not np.isfinite(roundoff).all() or float(roundoff.max())>=extrema_error_m:
        raise FloatingResponseError('time/phase/motion precision is insufficient for waterline extrema resolution')
    duration=float(t[-1]-t[0])
    initial=duration*float(w.max())*4/math.pi
    if not math.isfinite(initial) or initial>max_samples-1:
        raise FloatingResponseError('waterline continuous interval exceeds extrema resolution budget')
    intervals=max(1,math.ceil(initial)) if duration else 0
    weights=np.exp(1j*phase)[:,None]*coefficients
    # At most 128 times and 128 positions are materialized in each work block.
    while True:
        checkpoint()
        upper=np.full(E.shape[1],-np.inf);lower=-upper.copy()
        upper_t=np.zeros(E.shape[1]);lower_t=np.zeros(E.shape[1])
        count=intervals+1
        largest_step=0.;previous_time=None
        for start in range(0,count,128):
            checkpoint()
            indices=np.arange(start,min(start+128,count))
            sample_t=t[0]+duration*(indices/intervals) if intervals else np.array([t[0]])
            if previous_time is not None:largest_step=max(largest_step,float(sample_t[0]-previous_time))
            if len(sample_t)>1:largest_step=max(largest_step,float(np.diff(sample_t).max()))
            previous_time=sample_t[-1]
            time_phase=np.exp(-1j*sample_t[:,None]*w)
            for p0 in range(0,E.shape[1],128):
                checkpoint()
                end=min(p0+128,E.shape[1]);v=(time_phase@weights[:,p0:end]).real
                hi=v.argmax(axis=0);lo=v.argmin(axis=0);cols=np.arange(end-p0)
                maxima=v[hi,cols];minima=v[lo,cols]
                mask=maxima>upper[p0:end];upper_t[p0:end][mask]=sample_t[hi[mask]]
                mask2=minima<lower[p0:end];lower_t[p0:end][mask2]=sample_t[lo[mask2]]
                upper[p0:end]=np.maximum(upper[p0:end],maxima)
                lower[p0:end]=np.minimum(lower[p0:end],minima)
        interpolation_error=curvature*largest_step**2/8
        error=interpolation_error+roundoff
        if np.any(upper>=c) or np.any(-lower>=c):
            i=int(np.argmax(np.maximum(upper,-lower)/c));rise=upper[i]>=-lower[i]
            value=upper[i] if rise else -lower[i];when=upper_t[i] if rise else lower_t[i]
            raise FloatingResponseError(f'relative waterline {"rise" if rise else "fall"} {value:.6g} m '
                f'reaches clearance {c[i]:.6g} m at point {i}, t={when:.9g} s')
        certified=np.all(upper+error<c) and np.all(-lower+error<c)
        if certified and float(error.max())<=extrema_error_m:break
        if not intervals or intervals*2+1>max_samples:
            raise FloatingResponseError('waterline continuous extrema unresolved within resolution budget; no admission')
        intervals*=2
    hi=int(upper.argmax());lo=int(lower.argmin())
    return dict(criterion=CRITERION,interval_s=[float(t[0]),float(t[-1])],samples=count,
        maximum_m=float(upper[hi]),maximum_time_s=float(upper_t[hi]),maximum_point_index=hi,
        maximum_point_world_m=P[hi].tolist(),minimum_m=float(lower[lo]),minimum_time_s=float(lower_t[lo]),
        minimum_point_index=lo,minimum_point_world_m=P[lo].tolist(),
        maximum_upper_bound_m=float((upper+error).max()),minimum_lower_bound_m=float((lower-error).min()),
        extrema_error_bound_m=float(error.max()),amplitude_sum_bound_m=float(amplitude_bound.max()),
        interpolation_error_bound_m=float(interpolation_error.max()),roundoff_allowance_m=float(roundoff.max()),
        maximum_step_s=largest_step,
        minimum_certified_clearance_margin_m=float(np.min(c-np.maximum(upper+error,-lower+error))),
        clearance_m=c.tolist(),admitted=True)
