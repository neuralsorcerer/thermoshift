# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
from decimal import Decimal, DefaultContext, Inexact, localcontext
from fractions import Fraction

import numpy as np
import pyarrow as pa
import pytest

from thermoshift import Config, simulate
from thermoshift.random import split_codes
from thermoshift.simulator import thermal_step


def test_thermal_solution_matches_hand_calculation():
    # C/G=2 h, no forcing: the 10 degC gap decays by exp(-1/2).
    result = thermal_step(20.0, 30.0, 2.0, 4.0, 0.0, 0.0)
    assert result == pytest.approx(30 - 10 * np.exp(-0.5))
    assert thermal_step(25.0, 25.0, 2.0, 4.0, 3.0, 3.0) == pytest.approx(25.0)


@pytest.mark.parametrize("conductance", [0.0, 1e-310, np.nextafter(0.0, 1.0)])
def test_thermal_solution_at_insulated_limit(conductance):
    # With no ambient transfer, 3 kW heats 4 kWh/degC by 0.75 degC in one hour.
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        result = thermal_step(20.0, 30.0, conductance, 4.0, 3.0, 0.0)
    assert result == pytest.approx(20.75, abs=1e-12)


def test_thermal_solution_promotes_and_broadcasts_array_inputs():
    conductance = np.array([[0], [2]], dtype=np.uint64)
    result = thermal_step([20, 25], 30, conductance, 4, [3, 0], 0)
    expected = np.array([[20.75, 25.0], [31.5 + (20 - 31.5) * np.exp(-0.5), 30 - 5 * np.exp(-0.5)]])
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "conductance,capacity",
    [(-1, 4), (1, 0), (1, -4), (np.nan, 4), (np.inf, 4), (1, np.nan), (1, np.inf)],
)
def test_thermal_solution_rejects_invalid_physical_parameters(conductance, capacity):
    with pytest.raises(ValueError, match="conductance.*capacity"):
        thermal_step(20, 30, conductance, capacity, 3, 0)


@pytest.mark.parametrize(
    "arguments",
    [
        (np.nan, 30, 2, 4, 3, 0),
        (20, np.inf, 2, 4, 3, 0),
        (20, 30, 2, 4, -np.inf, 0),
        (20, 30, 2, 4, 3, np.nan),
    ],
)
def test_thermal_solution_rejects_nonfinite_forcing(arguments):
    with pytest.raises(ValueError, match="must be finite"):
        thermal_step(*arguments)


def test_thermal_solution_reports_incompatible_shapes():
    with pytest.raises(ValueError, match="broadcast-compatible"):
        thermal_step(np.zeros(2), np.zeros(3), 2, 4, 3, 0)


@pytest.mark.parametrize(
    "temperature",
    [
        "25",
        b"25",
        np.array(["25"], dtype=object),
        np.array([(25.0,)], dtype=[("temperature", "f8")]),
        3 + 2j,
        np.complex128(3 + 2j),
        np.array([np.complex64(3 + 2j)], dtype=object),
        np.datetime64("NaT", "ns"),
        np.timedelta64(20, "D"),
        np.array([np.datetime64("2026", "ns")], dtype=object),
        np.array([np.timedelta64(20, "D")], dtype=object),
        {"temperature": 25},
    ],
)
def test_thermal_solution_rejects_nonnumeric_and_complex_dtypes(temperature):
    with pytest.raises(ValueError, match="real numbers"):
        thermal_step(temperature, 30, 2, 4, 3, 0)


def test_thermal_solution_accepts_object_arrays_of_real_numbers():
    temperatures = np.array([Decimal("20.25"), Fraction(41, 2)], dtype=object)
    result = thermal_step(temperatures, 30, 2, 4, 3, 0)
    np.testing.assert_array_equal(result, thermal_step([20.25, 20.5], 30, 2, 4, 3, 0))


def test_thermal_solution_rejects_masked_values():
    with pytest.raises(ValueError, match="a real value at every position"):
        thermal_step(np.ma.array([20.0], mask=[True]), 30, 2, 4, 3, 0)


def test_thermal_solution_rejects_inputs_outside_float64():
    with np.errstate(over="ignore"):
        extended = np.longdouble(np.finfo(np.float64).max) * np.longdouble(2)
    with np.errstate(all="raise"):
        for temperature in (extended, 10**400):
            with pytest.raises(ValueError, match="must be finite"):
                thermal_step(temperature, 30, 2, 4, 3, 0)


def test_thermal_solution_keeps_validation_for_empty_broadcasts():
    result = thermal_step(np.empty((2, 0)), 30, 2, 4, 3, 0)
    assert result.shape == (2, 0)
    assert result.dtype == np.float64
    with pytest.raises(ValueError, match="conductance"):
        thermal_step([], 30, -2, 4, 3, 0)
    with pytest.raises(ValueError, match="outdoor.*must be finite"):
        thermal_step([], np.inf, 2, 4, 3, 0)


def test_thermal_solution_handles_overflowing_rate():
    # With C/G far below one hour, temperature reaches the forced equilibrium.
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        result = thermal_step(20, 30, 1e200, 1e-200, 3e200, 0)
    assert result == pytest.approx(33.0)


def test_thermal_solution_keeps_opposing_extreme_terms_representable():
    # Both differences overflow float64 on their own, yet every scaled term and
    # the final sum are representable, so the factored float64 path finishes.
    # Expectations are exact rationals: a platform whose longdouble is only as
    # wide as float64 cannot evaluate the unfactored form as a reference.
    result = thermal_step(1e308, -1e308, 1, 1, -1e308, 1e308)
    alpha = Fraction(float(-np.expm1(-1.0)))
    # With conductance = capacity = 1 the solution is
    # (1 - alpha) * temp + alpha * outdoor + (heat - cooling) * alpha, and here
    # temp = +1e308, outdoor = -1e308, heat = -1e308 and cooling = +1e308.
    expected = Fraction(1e308) * ((1 - alpha) - alpha - 2 * alpha)
    assert np.isfinite(result)
    assert result == pytest.approx(float(expected))


def test_thermal_solution_recovers_representable_result_after_intermediate_overflow():
    # A heat response far above one overflows each separate forcing product
    # while their difference stays representable.
    conductance = capacity = 1e-9
    heat, cooling = 1e301, 1e301 - 1e290
    response = Fraction(float(-np.expm1(-1.0))) / Fraction(conductance)
    with np.errstate(over="ignore"):
        assert not np.isfinite(np.float64(heat) * float(response))
    result = thermal_step(0.0, 0.0, conductance, capacity, heat, cooling)
    expected = (Fraction(heat) - Fraction(cooling)) * response
    assert result == pytest.approx(float(expected))


@pytest.mark.parametrize(
    "arguments,expected",
    [
        ((0, 0, 0, 1e-310, 1e-310, 0), 1),
        ((1e308, 0, 1, 0.025, 0, 0), 1e308 * math.exp(-40)),
        ((1e308, 1e308, 1, 0.025, 0, 1e308), 1e308 * math.exp(-40)),
        ((0, 1e308, 1e-200, 1e200, 0, 0), 1e-92),
        ((1e308, 0, 735, 1, 0, 0), math.exp(math.log(1e308) - 735)),
    ],
)
def test_thermal_solution_preserves_finite_results_at_float64_limits(arguments, expected):
    with np.errstate(all="raise"):
        result = thermal_step(*arguments)
    assert result == pytest.approx(expected, rel=2e-12, abs=0)


def test_thermal_solution_sums_subnormal_terms_before_rounding():
    smallest = float.fromhex("0x0.0000000000001p-1022")
    # Each contribution is roughly one third of the smallest subnormal.
    # Rounded separately both vanish, but the sum rounds up.
    with np.errstate(all="raise"):
        result = thermal_step([smallest, 30], 0, 2, 1.8, [smallest, 0], 0)
        ordinary = thermal_step(30, 0, 2, 1.8, 0, 0)
    np.testing.assert_array_equal(result, [smallest, ordinary])


def test_thermal_solution_uses_its_own_precision_and_rounding_context(monkeypatch):
    monkeypatch.setitem(DefaultContext.traps, Inexact, True)
    result = thermal_step(1e308, 0, 735, 1, 0, 0)
    assert result == pytest.approx(math.exp(math.log(1e308) - 735), rel=2e-12, abs=0)


def test_thermal_solution_resolves_nearly_balanced_opposing_temperatures():
    rate = math.log(2)
    with localcontext() as reference:
        reference.prec = 100
        offset = Decimal(2).ln() - Decimal.from_float(rate)
        expected = float(20 * (offset.exp() - 1))
    result = thermal_step(np.full(64, 20.0), -20.0, rate, 1.0, 0.0, 0.0)
    np.testing.assert_allclose(result, expected, rtol=2e-13, atol=0)


def test_thermal_solution_resolves_deep_cancellation_with_multiple_forcing_terms():
    # Three float64 terms approximate the equilibrium needed to cancel the
    # indoor transient. Their remaining imbalance is smaller than 1e-40.
    with localcontext() as reference:
        reference.prec = 120
        growth = Decimal(1).exp() - 1
        equilibrium = -1 / growth
        outdoor = float(equilibrium)
        residual = equilibrium - Decimal.from_float(outdoor)
        heat = float(residual)
        cooling = -float(residual - Decimal.from_float(heat))
        forcing = sum(Decimal.from_float(value) for value in (outdoor, heat, -cooling))
        expected = float((1 + growth * forcing) / (1 + growth))
    assert 0 < abs(expected) < 1e-40
    result = thermal_step(1.0, outdoor, 1.0, 1.0, heat, cooling)
    assert result == pytest.approx(expected, rel=2e-13, abs=0)


def test_thermal_solution_rejects_truly_nonfinite_result_from_finite_inputs():
    with pytest.raises(ValueError, match="produce a nonfinite temperature"):
        thermal_step(1e308, 1e308, 0, 1, 1e308, -1e308)


def test_batch_size_does_not_change_numeric_records():
    config = Config(rows=168 * 41 - 7)
    large_x, large_o, large_s = simulate(config, 0, config.buildings)
    pieces = [
        simulate(config, lo, min(lo + 7, config.buildings)) for lo in range(0, config.buildings, 7)
    ]
    assert large_x.equals(pa.concat_tables([x for x, _, _ in pieces]))
    assert large_o.equals(pa.concat_tables([o for _, o, _ in pieces]))
    np.testing.assert_array_equal(large_s, np.concatenate([s for _, _, s in pieces]))


def test_simulate_requires_config_instance_before_accessing_it():
    with pytest.raises(TypeError, match="Config instance"):
        simulate({}, 0, 1)


def test_ids_remain_int64_beyond_two_billion_rows():
    config = Config(rows=3_000_000_017)
    x, _, _ = simulate(config, config.buildings - 2, config.buildings)
    ids = x["row_id"].to_numpy()
    assert ids.dtype == np.int64
    assert ids[-1] == config.rows - 1
    assert np.all(np.diff(ids) == 1)
    assert x["episode_end"][-1].as_py() is True


def test_prefix_stability_across_dataset_sizes_except_end_marker():
    a, b = Config(rows=1503), Config(rows=2500)
    xa, oa, sa = simulate(a, 0, a.buildings)
    xb, ob, sb = simulate(b, 0, a.buildings)
    assert xa.drop(["episode_end"]).equals(xb.slice(0, 1503).drop(["episode_end"]))
    assert oa.equals(ob.slice(0, 1503))
    np.testing.assert_array_equal(sa, sb[:1503])


def test_split_assignment_is_disjoint_and_stable():
    ids = np.arange(10000)
    a = split_codes(ids, 42)
    np.testing.assert_array_equal(a[:2000], split_codes(ids[:2000], 42))
    assert set(a.tolist()) == set(range(5))
    assert np.mean(a == 0) == pytest.approx(0.7, abs=0.025)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rows": 0},
        {"rows": -1},
        {"rows": 1.5},
        {"seed": -1},
        {"episode_steps": 1},
        {"exploration": 0},
        {"exploration": float("nan")},
        {"comfort_weight": float("nan")},
        {"shard_buildings": 0},
        {"compression": "none"},
        {"compression_level": 0},
        {"compression_level": 20},
        {"comfort_weight": 1e6},
        {"carbon_weight": 1e6},
        {"comfort_weight": -1.0},
        {"hidden_confounding": 1},
    ],
)
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


@pytest.mark.parametrize(
    "field,value,rejected",
    [
        ("exploration", np.float64(0.15), "float64"),
        ("comfort_weight", np.float32(0.3), "float32"),
        ("rows", np.int64(1000), "int64"),
        ("seed", np.int32(42), "int32"),
    ],
)
def test_numpy_scalars_are_rejected_by_name(field, value, rejected):
    # NumPy is a core dependency, so a NumPy scalar is the likeliest mistake
    # here. It cannot be fingerprinted, and the error must say which type came in.
    with pytest.raises(ValueError, match=rejected):
        Config(**{field: value})


@pytest.mark.parametrize("field,value", [("compression", "zstd"), ("schema_version", "2.0")])
def test_configuration_rejects_array_string_values(field, value):
    # Single-element arrays compare equal to strings but cannot be fingerprinted.
    with pytest.raises(ValueError):
        Config(**{field: np.array([value])})
