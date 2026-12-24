from collections import deque
from decimal import Decimal
from fractions import Fraction
import subprocess
import sys
import warnings

import numpy as np
import pytest
from anyfesolver import floating_waterline
from anyfesolver.floating_response import FloatingResponseError
from anyfesolver.floating_waterline import relative_waterline_history


def run(eta=(1.,),w=(1.,),phase=(0.,),times=(0.,1.),**kwargs):
    E=np.asarray(eta,dtype=complex).reshape(len(w),-1)
    return relative_waterline_history(E,np.zeros((E.shape[1],3)),np.zeros(3),np.eye(3),
        np.zeros((len(w),6)),np.ones(len(w)),w,phase,times,clearance=kwargs.pop('clearance',2.),**kwargs)


def test_amplitude_bound_can_exceed_clearance_but_saved_realization_is_admitted():
    r=run((1.,1.),w=(1.,1.01),phase=(0.,np.pi),times=(0.,.1),clearance=.1)
    assert r['amplitude_sum_bound_m']==2.
    assert r['admitted'] and r['maximum_upper_bound_m']<.1
    assert r['minimum_lower_bound_m']>-.1


def test_between_output_samples_peak_refuses():
    # Both requested output values are zero; the continuous interior reaches -1.
    with pytest.raises(FloatingResponseError,match='waterline fall'):
        run(w=(np.pi/2,),phase=(-np.pi/2,),times=(0.,2.),clearance=.5)


def test_selected_interval_uses_absolute_saved_phase():
    r=run(w=(1.,),phase=(np.pi/2,),times=(0.,.01),clearance=.1)
    assert r['admitted']
    with pytest.raises(FloatingResponseError,match='reaches clearance'):
        run(w=(1.,),phase=(np.pi/2,),times=(1.,1.01),clearance=.1)
    # A single selected time is checked at its real timestamp, not reset to zero.
    assert run(phase=(np.pi/2,),times=(0.,),clearance=.1)['extrema_error_bound_m']<1.e-12
    with pytest.raises(FloatingResponseError):run(phase=(np.pi/2,),times=(1.,),clearance=.1)


def test_analytic_extrema_are_enclosed_with_error_and_locations():
    r=run(eta=(1.,-.25j),phase=(.43,),times=(0.,2*np.pi),extrema_error_m=1e-5)
    e=r['extrema_error_bound_m']
    assert r['maximum_m']<=1.+1e-14 and r['maximum_upper_bound_m']>=1.-1e-14
    assert r['minimum_m']>=-1.-1e-14 and r['minimum_lower_bound_m']<=-1.+1e-14
    assert e<=1e-5 and 1.-r['maximum_m']<=e+1e-14
    assert r['maximum_point_index']==0 and r['minimum_point_index']==0
    assert abs(r['maximum_time_s']-.43)<.01


def test_rigid_heave_is_subtracted_and_per_point_clearance_is_used():
    report=relative_waterline_history([[1.,1.1]],[[0,0,0],[1,0,0]],[0,0,0],np.eye(3),
        [[0,0,1,0,0,0]],[1.],[1.],[0.],[0.,1.],clearance=[.001,.2])
    assert report['amplitude_sum_bound_m']==pytest.approx(.1)
    assert report['admitted']
    with pytest.raises(FloatingResponseError,match='point 1'):
        relative_waterline_history([[0.,1.]],[[0,0,0],[1,0,0]],[0,0,0],np.eye(3),
            np.zeros((1,6)),[1.],[1.],[0.],[0.,1.],clearance=[2.,.2])


@pytest.mark.parametrize('kwargs',[
    dict(w=(0.,)),dict(w=(np.nan,)),dict(phase=(np.nan,)),dict(eta=(np.inf,)),
    dict(times=(1.,0.)),dict(times=()),dict(clearance=0.),dict(extrema_error_m=0.),
    dict(max_samples=True),dict(phase=(0.,1.)),
])
def test_invalid_input_refuses(kwargs):
    with pytest.raises(FloatingResponseError):run(**kwargs)


def test_unresolved_interval_and_cancellation_refuse():
    with pytest.raises(FloatingResponseError,match='unresolved'):
        run(times=(0.,1.),clearance=1.0000001,max_samples=9)
    with pytest.raises(FloatingResponseError,match='budget'):
        run(times=(0.,1e6))
    with pytest.raises(FloatingResponseError,match='cancelled'):
        run(cancel=lambda:True)


def test_invalid_motion_reference_refuses_before_time_evaluation():
    with pytest.raises(FloatingResponseError,match='finite'):
        relative_waterline_history([[1.]],[[0,0,0]],[np.nan,0,0],np.eye(3),
            np.zeros((1,6)),[1.],[1.],[0.],[0.,1.],clearance=2.)


def test_cancellation_is_polled_during_chunk_evaluation():
    calls=[]
    def cancel():
        calls.append(True)
        return len(calls)==5
    with pytest.raises(FloatingResponseError,match='cancelled'):
        run(times=(0.,100.),cancel=cancel)
    assert len(calls)==5


def test_exact_multifrequency_curvature_uses_squared_frequencies():
    r=run(eta=(.1,.2),w=(2.,3.),phase=(0.,0.),times=(0.,.01))
    assert r['maximum_step_s']==.01
    assert r['interpolation_error_bound_m']==pytest.approx((4*.1+9*.2)*.01**2/8,rel=1e-13)


def test_lower_bound_alone_can_refuse_unresolved_admission():
    with pytest.raises(FloatingResponseError,match='unresolved'):
        run(eta=(-1.,),w=(2.,),times=(0.,.1),clearance=1.0000001,max_samples=9)


def test_huge_absolute_time_cannot_create_an_aliased_certificate():
    t0=float(2**53);w=np.pi/2;phase=float(np.angle(np.exp(1j*w*t0))+np.pi/2)
    with pytest.raises(FloatingResponseError,match='precision'):
        run(w=(w,),phase=(phase,),times=(t0,t0+4),clearance=.9)


def test_complex_rotations_and_nonzero_reference_match_explicit_world_kinematics():
    cx,sx=np.cos(.3),np.sin(.3);cy,sy=np.cos(.2),np.sin(.2)
    Q=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])@np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    cg=np.array([1.,2.,3.]);points=np.array([[4.,5.,0.],[-2.,0.,0.]])
    h=np.array([.2j,0.,.1,.2+.1j,.1j,.05])
    dz=(Q@h[:3])[2]+np.cross(Q@h[3:],points-cg)[:,2]
    relative=np.array([.25,.5j])
    actual=relative_waterline_history([dz+relative],points,cg,Q,[h],[.2],[2.],[.4],[0.,.1],clearance=2.)
    expected=relative_waterline_history([relative],points,cg,np.eye(3),np.zeros((1,6)),[.2],[2.],[.4],[0.,.1],clearance=2.)
    for name in ('minimum_m','maximum_m','maximum_upper_bound_m','minimum_lower_bound_m'):
        assert actual[name]==pytest.approx(expected[name],abs=1e-12)


def _case(**changes):
    values=dict(eta_total=[[1.]],points_world=[[0.,0.,0.]],cg_world=[0.,0.,0.],Q0=np.eye(3),Hq=np.zeros((1,6)),
        amplitudes=[1.],omegas=[1.],phases=[0.],times=[0.,.01],clearance=2.)
    values.update(changes)
    return relative_waterline_history(**values)


def test_rounding_of_cancelling_wave_and_hull_motion_is_not_admitted():
    """The computed relative motion is -1 m, the exact one -1.4996 m, clearance 1.2 m."""
    from fractions import Fraction
    exact=Fraction(-6000000000000001)-(Fraction(.1)-Fraction(.7))*10**16
    assert float(abs(exact))>1.2
    with pytest.raises(FloatingResponseError,match='precision'):
        _case(points_world=[[1e16,1e16,0.]],Hq=[[0,0,0,.1,.7,0]],eta_total=[[-6000000000000001.]],clearance=1.2)


def test_rounding_allowance_covers_cancellation_at_every_scale():
    """Exact rational kinematics against the reported bounds, hull far from the origin."""
    from fractions import Fraction as F
    rng=np.random.default_rng(3)
    for scale in (1e2,1e5,1e8,1e10):
        for _ in range(40):
            P=rng.uniform(-scale,scale,3);cg=rng.uniform(-scale,scale,3);h=rng.uniform(-1,1,6)
            dz=F(h[2])+F(h[3])*(F(P[1])-F(cg[1]))-F(h[4])*(F(P[0])-F(cg[0]))
            eta=float(dz)+rng.uniform(-.5,.5);exact=F(eta)-dz
            r=_case(points_world=[P],cg_world=cg,Hq=[h],eta_total=[[eta]],times=[0.])
            assert F(r['minimum_lower_bound_m'])<=exact<=F(r['maximum_upper_bound_m'])
            assert r['roundoff_allowance_m']<1e-3


@pytest.mark.parametrize('name,value',[
    ('times',np.array([0+1e9j,1])),('points_world',np.array([[1j,0,0]])),('amplitudes',np.array([1+1j])),
    ('omegas',np.array([1+1j])),('phases',np.array([1j])),('clearance',2+1j),('cg_world',np.array([1j,0,0])),
    ('Q0',np.eye(3)*(1+1j)),('cg_world',[0.,0.]),('times',[0,10**400]),('times',['a']),
    ('eta_total',[[1.],[1.,2.]]),('times',np.ma.array([0.,1.],mask=[True,False])),('extrema_error_m','a'),('extrema_error_m',1j),
])
def test_input_that_is_not_real_numbers_of_the_right_shape_refuses(name,value):
    with pytest.raises(FloatingResponseError):_case(**{name:value})


def _single(**changes):
    values = dict(
        eta_total=[[1.0]], points_world=[[0.0, 0.0, 0.0]], cg_world=[0.0, 0.0, 0.0], Q0=np.eye(3),
        Hq=np.zeros((1, 6)), amplitudes=[1.0], omegas=[1.0], phases=[0.0], times=[0.0, 1.0], clearance=2.0,
    )
    values.update(changes)
    return relative_waterline_history(**values)


@pytest.mark.parametrize(
    "changes",
    [
        # A rotation of 1e-330 rad underflows, but its lever arm and amplitude make it a rise of 1 m.
        dict(Q0=[[1, -1e-200, 0], [1e-200, 1, 0], [0, 0, 1]], Hq=[[0, 0, 0, 0, 1e-130, 0]],
             points_world=[[0, 1e200, 0]], eta_total=[[0.0]], amplitudes=[1e130], times=[0, 0.01], clearance=0.5),
        # The curvature underflows, but the time step makes it matter: the crest is 1e-30, above the clearance.
        dict(eta_total=[[1e-30]], omegas=[1e-148], phases=[0.25], times=[0, 5e147], clearance=9.9e-31),
        # The square of the time step overflows.
        dict(omegas=[1e-156], times=[0, 1e155]),
    ],
    ids=["rotation-underflow", "curvature-underflow", "step-overflow"],
)
def test_products_that_underflow_or_overflow_are_refused(changes) -> None:
    with pytest.raises(FloatingResponseError):
        _single(**changes)


@pytest.mark.parametrize(
    "name, value",
    [("eta_total", [[2e20]]), ("points_world", [[0, 0, 2e20]]), ("cg_world", [0, 0, 2e20]),
     ("Hq", [[2e20, 0, 0, 0, 0, 0]]), ("amplitudes", [2e20]), ("omegas", [2e20]), ("phases", [2e20]),
     ("times", [0, 2e20]), ("times", [-2e20, 0])],
)
def test_values_beyond_any_physical_size_are_refused(name, value) -> None:
    with pytest.raises(FloatingResponseError, match="1e\\+20"):
        _single(**{name: value})


def test_a_clearance_near_the_underflow_range_is_never_admitted() -> None:
    for clearance in (1e-300, 5e-324):
        with pytest.raises(FloatingResponseError):
            _single(eta_total=[[0.0]], clearance=clearance)


def test_tiny_components_of_an_ordinary_case_are_still_accepted() -> None:
    result = _single(eta_total=[[1.0], [1e-300]], Hq=np.full((2, 6), 1e-310), amplitudes=[1.0, 1e-200],
                     omegas=[1.0, 1e-170], phases=[0.0, 0.0])
    assert result["admitted"] and result["maximum_m"] == pytest.approx(1.0)


def test_an_unresolved_single_time_is_refused_at_once() -> None:
    calls = []

    def cancel() -> bool:
        calls.append(None)
        return len(calls) > 50

    with pytest.raises(FloatingResponseError, match="unresolved"):
        _single(times=[0.0], clearance=1 + 1e-15, max_samples=2, cancel=cancel)
    assert len(calls) <= 50
    assert _single(times=[0.0])["samples"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        dict(phases=np.array([np.complex128(1j)], dtype=object)),
        dict(phases=np.array([True], dtype=object)),
        dict(phases=np.array(["0"], dtype=object)),
        dict(eta_total=[np.ma.array([1.0], mask=True)]),
        dict(eta_total=(([np.ma.masked]),)),
        dict(times=[0.0, np.ma.array(1.0, mask=True)]),
    ],
    ids=["object-complex", "object-bool", "object-text", "nested-mask", "masked-constant", "masked-scalar"],
)
def test_information_hidden_in_nested_input_is_refused(changes) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(FloatingResponseError):
            _single(**changes)


@pytest.mark.parametrize(
    "value",
    [deque([np.ma.array([0.0], mask=True)]), deque([[1.0]]), memoryview(np.ones((1, 1))), {0: 1.0}],
    ids=["deque-mask", "deque", "memoryview", "dict"],
)
def test_only_plain_numbers_lists_and_arrays_are_read(value) -> None:
    with pytest.raises(FloatingResponseError):
        _single(eta_total=value)


def test_exact_number_types_are_read_as_their_nearest_float() -> None:
    expected = _single(amplitudes=[0.1])
    assert _single(amplitudes=[Decimal("0.1")]) == expected
    assert _single(amplitudes=[Fraction(1, 10)]) == expected
    assert _single(amplitudes=np.array([0.1], dtype=object)) == expected


def test_the_size_limit_is_on_the_complex_magnitude() -> None:
    with pytest.raises(FloatingResponseError, match="1e\\+20"):
        _single(eta_total=[[1e20 + 1e20j]], amplitudes=[1e-20])


def test_the_error_settings_of_the_caller_do_not_change_the_answer() -> None:
    with np.errstate(over="raise", under="raise"):
        with pytest.raises(FloatingResponseError, match="reaches clearance"):
            _single(clearance=1e-320)
        assert _single(eta_total=[[1.0], [1e-300]], Hq=np.zeros((2, 6)), amplitudes=[1.0, 1e-200],
                       omegas=[1.0, 1.0], phases=[0.0, 0.0])["admitted"]


def test_arithmetic_that_drops_subnormal_numbers_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(floating_waterline, "_keeps_subnormals", lambda: False)
    with pytest.raises(FloatingResponseError, match="subnormal"):
        _single()


@pytest.mark.skipif(sys.platform != "win32", reason="sets the processor mode through the Windows C runtime")
def test_the_processor_mode_that_drops_subnormal_numbers_is_noticed() -> None:
    code = """
import ctypes, numpy as np
from anyfesolver import floating_waterline as module
from anyfesolver.floating_response import FloatingResponseError
assert module._keeps_subnormals()
control = ctypes.cdll.ucrtbase._controlfp
control.restype = ctypes.c_uint
Q = np.eye(3, dtype=np.float32); Q[0, 1] = -1e-40; Q[1, 0] = 1e-40
control(0x01000000, 0x03000000)
try:
    module.relative_waterline_history([[0.0]], [[0, 1e20, 0]], [0, 0, 0], Q, [[0, 0, 0, 0, 1e20, 0]],
                                      [1.0], [1.0], [0.0], [0.0], clearance=0.5)
    answer = 'admitted'
except FloatingResponseError as error:
    answer = str(error)
control(0, 0x03000000)
print(answer)
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "subnormal" in done.stdout


def test_a_low_precision_tolerance_is_not_exceeded() -> None:
    tolerance = np.float16(0.001)
    case = dict(eta_total=[[80.04]], omegas=[0.01], phases=[0.005], clearance=81.0, max_samples=3)
    result = _single(**case, extrema_error_m=tolerance)
    assert result["extrema_error_bound_m"] <= float(tolerance)
    assert result == _single(**case, extrema_error_m=float(tolerance))
