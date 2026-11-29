"""Property tests for docs/meter_spec.md: positions, directions, carry rule, determinacy."""
import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from dialtrust.renderer import meter as R
from dialtrust.verifier import meter_reader as V


def exact_vq(n):
    return st.integers(min_value=0, max_value=10 ** (n + 4) - 1)


def deltas_for(n, limit):
    return st.lists(st.floats(-limit, limit, allow_nan=False), min_size=n - 1, max_size=n - 1) \
        .map(lambda xs: [0.0] + xs)


@given(e=st.floats(0, 10, exclude_max=True, allow_nan=False), k=st.integers(0, 5))
def test_angle_position_round_trip(e, k):
    back = V.angle_to_position(R.angle_of(e, k), k)
    assert abs((back - e + 5) % 10 - 5) < 1e-9


@given(e=st.floats(0.01, 9.99, allow_nan=False))
def test_adjacent_dials_are_mirror_images(e):
    a0, a1 = R.angle_of(e, 0), R.angle_of(e, 1)
    assert abs(((a0 + a1) % 360)) < 1e-9 or abs(((a0 + a1) % 360) - 360) < 1e-9


def test_direction_alternates_and_rightmost_is_clockwise():
    assert [R.direction(k) for k in range(6)] == [1, -1, 1, -1, 1, -1]
    assert V._dir(0) == 1 and all(V._dir(k) == R.direction(k) for k in range(8))


@given(data=st.data(), n=st.sampled_from([4, 5]))
def test_positions_satisfy_p_k_equals_d_k_plus_lower_over_ten(data, n):
    vq = data.draw(exact_vq(n))
    p, d = R.positions(vq, n), R.true_digits(vq, n)
    assert d == [(vq // 10 ** (k + 4)) % 10 for k in range(n)]
    for k in range(1, n):
        assert abs((p[k] - p[k - 1] / 10) - d[k]) < 1e-9
    assert sum(x * 10 ** k for k, x in enumerate(d)) == vq // 10 ** 4


@settings(max_examples=400, deadline=None)
@given(data=st.data(), n=st.sampled_from([4, 5]), limit=st.sampled_from([0.10, 0.30]))
def test_carry_rule_recovers_true_digits_for_all_valid_offsets(data, n, limit):
    vq = data.draw(exact_vq(n))
    deltas = data.draw(deltas_for(n, limit))
    e = R.observed_positions(vq, deltas)
    digits, margins = V.decode_carry(e)
    assert digits == R.true_digits(vq, n)
    assert min(margins[1:]) >= 0.5 - limit - 1e-9
    # verifier-side and generator-side margins are the same quantity
    assert all(abs(a - b) < 1e-9 for a, b in zip(margins, R.margins(vq, deltas)))


def test_plain_carry_rule_fails_on_wrap_and_resolved_form_does_not():
    # V = 99.9 on 3 dials: p_1 = 9.99, delta_1 = +0.2 puts dial 1 past 12 o'clock (reads 0.19).
    vq = 999_000
    deltas = [0.0, 0.2, 0.0]
    e = R.observed_positions(vq, deltas)
    assert R.true_digits(vq, 3) == [9, 9, 0]
    assert V.decode_carry(e)[0] == [9, 9, 0]
    assert V.decode_carry_raw(e) != [9, 9, 0]


# ---- determinacy rules

def test_units_dial_within_012_of_integer_is_rejected():
    for frac in (0.0, 0.05, 0.119, 0.881, 0.95):
        vq = 12 * 10 ** 4 + round(frac * 10 ** 4)
        assert R.check_determinacy(vq, [0.0, 0.0, 0.0, 0.0], "normal") == "ambiguous_units_dial"
    for frac in (0.121, 0.5, 0.879):
        vq = 12 * 10 ** 4 + round(frac * 10 ** 4)
        assert R.check_determinacy(vq, [0.0, 0.0, 0.0, 0.0], "normal") is None


def test_offset_limits_per_slice():
    vq = 1234 * 10 ** 4 + 5000
    assert R.check_determinacy(vq, [0, 0.11, 0, 0], "normal") == "delta_out_of_range"
    assert R.check_determinacy(vq, [0, 0.10, 0, 0], "normal") is None
    assert R.check_determinacy(vq, [0, 0.29, 0, 0], "carry_boundary") is None
    assert R.check_determinacy(vq, [0, 0, -0.31, 0], "carry_boundary") == "delta_out_of_range"


def test_margin_rule_fires_when_offset_limit_is_loosened(monkeypatch):
    monkeypatch.setitem(R.DELTA_LIMIT, "carry_boundary", 0.45)
    vq = 1234 * 10 ** 4 + 5000
    assert R.check_determinacy(vq, [0, 0.40, 0, 0], "carry_boundary") == "margin_too_small"


def test_slice_assignment_is_stratified():
    for share in (0.3, 0.25, 0.5):
        n = 200
        got = sum(R.slice_for(i, share) == "carry_boundary" for i in range(n))
        assert abs(got - n * share) <= 1


@settings(deadline=None, max_examples=60)
@given(seed=st.integers(0, 10 ** 6), index=st.integers(0, 500))
def test_sampled_boundary_params_obey_their_own_contract(seed, index):
    p = R.sample_meter_params(seed, index, 1.0)          # share 1.0: always boundary slice
    assert p.slice == "carry_boundary" and 1 <= p.boundary_dial < p.n_dials
    d = list(p.deltas)
    assert d[0] == 0 and max(abs(x) for x in d) <= 0.30 + 1e-9
    e = R.observed_positions(p.vq, d)
    digits = R.true_digits(p.vq, p.n_dials)
    k = p.boundary_dial
    assert R.naive_digits(e)[k] != digits[k]             # pointer is on the wrong side of the boundary
    assert V.decode_carry(e)[0] == digits                # carry rule still correct


@settings(deadline=None, max_examples=60)
@given(seed=st.integers(0, 10 ** 6), index=st.integers(0, 500))
def test_sampled_normal_params_obey_limits(seed, index):
    p = R.sample_meter_params(seed, index, 0.0)
    assert p.slice == "normal" and max(abs(x) for x in p.deltas) <= 0.10 + 1e-9
    assert 0 <= p.vq < 10 ** (p.n_dials + 4)


def test_mirror_digits_differ_only_on_counter_clockwise_dials():
    vq = 56_789 * 10 ** 4 + 3000
    d = R.true_digits(vq, 5)
    e = R.observed_positions(vq, [0.0] * 5)
    m = R.mirror_digits(vq, e)
    assert all(m[k] == d[k] for k in (0, 2, 4))
    assert any(m[k] != d[k] for k in (1, 3))
