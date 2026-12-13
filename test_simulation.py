############################################## 
# Programmer: Piper Davidson 
# Class: ENSC 201-03, Fall 2026 
# Programming Assignment Final Project
# 12/1/26
#  
# Description: 
# Notes: 
############################################# 

import math
import matplotlib.pyplot as plt
import pytest
from matplotlib.backend_bases import MouseEvent

from simulation import (
    animate_spring,
    count_equilibrium_crossings,
    run_simulation,
    simulate_spring,
    step_spring,
)


def test_single_step_uses_semi_implicit_euler_update():
    next_position, next_velocity, acceleration = step_spring(
        position=0.1,
        velocity=0.0,
        mass=55.0,
        spring_k=1000.0,
        damping_c=100.0,
        time_step=0.001,
    )

    expected_acceleration = -(1000.0 * 0.1) / 55.0
    expected_velocity = expected_acceleration * 0.001
    expected_position = 0.1 + expected_velocity * 0.001
    assert acceleration == pytest.approx(expected_acceleration)
    assert next_velocity == pytest.approx(expected_velocity)
    assert next_position == pytest.approx(expected_position)


def test_initial_position_velocity_and_acceleration():
    result = simulate_spring(
        initial_position=0.2,
        initial_velocity=0.3,
        threshold=1.0,  # Stops immediately so the initial state is easy to check
    )

    time, position, velocity, acceleration, magnitude = result[0]

    assert time == 0.0
    assert position == 0.2
    assert velocity == 0.3

    expected_acceleration = -(1000.0 * 0.2 + 100.0 * 0.3) / 55.0
    assert acceleration == pytest.approx(expected_acceleration)

    natural_frequency = math.sqrt(1000.0 / 55.0)
    expected_magnitude = math.sqrt(0.2**2 + (0.3 / natural_frequency) ** 2)
    assert magnitude == pytest.approx(expected_magnitude)


def test_stops_when_motion_falls_below_threshold():
    threshold = 0.001
    result = simulate_spring(threshold=threshold)

    assert result[-1][4] < threshold
    assert result[-2][4] >= threshold


def test_stops_before_reaching_maximum_speed_when_enabled():
    time_step = 0.001
    result = simulate_spring(
        stop_at_max_velocity=True,
        minimum_peak_speed_m_s=0.25,
        time_step=time_step,
    )

    time, position, velocity, _, _ = result[-1]
    next_velocity = velocity - (
        1000.0 * position + 100.0 * velocity
    ) / 55.0 * time_step
    next_position = position + next_velocity * time_step
    next_acceleration = -(
        1000.0 * next_position + 100.0 * next_velocity
    ) / 55.0

    assert time > 0
    assert velocity * result[-1][3] >= 0
    assert next_velocity * next_acceleration < 0


def test_peak_speed_stop_waits_for_minimum_speed():
    baseline_run = run_simulation(
        stop_at_max_velocity=True,
        minimum_peak_speed_m_s=0.5,
    )
    custom_run = run_simulation(
        damping_c=20.0,
        initial_position=0.15,
        stop_at_max_velocity=True,
        minimum_peak_speed_m_s=0.5,
    )

    assert baseline_run["metrics"]["stopping_reason"] == "threshold"
    assert baseline_run["metrics"]["max_recorded_speed_m_s"] < 0.5
    assert custom_run["metrics"]["stopping_reason"] == "maximum_velocity"
    assert custom_run["metrics"]["max_recorded_speed_m_s"] >= 0.5


def test_counts_equilibrium_crossings_across_zero_position_samples():
    results = [
        (0.0, 0.1, 0.0, 0.0, 0.1),
        (0.1, 0.0, 0.0, 0.0, 0.0),
        (0.2, -0.1, 0.0, 0.0, 0.1),
        (0.3, 0.0, 0.0, 0.0, 0.0),
        (0.4, 0.1, 0.0, 0.0, 0.1),
    ]

    assert count_equilibrium_crossings(results) == 2


def test_stops_immediately_if_initial_motion_is_below_threshold():
    result = simulate_spring(
        initial_position=0.1,
        initial_velocity=0.0,
        threshold=0.2,
    )

    assert len(result) == 1
    assert result[0][4] < 0.2


def test_time_steps_match_requested_time_step():
    time_step = 0.001
    result = simulate_spring(threshold=0.05, time_step=time_step)

    for previous, current in zip(result, result[1:]):
        assert current[0] - previous[0] == pytest.approx(time_step)


def test_total_time_stops_at_exact_time_even_when_final_step_is_shorter():
    run = run_simulation(
        threshold=1e-12,
        time_step=0.01,
        total_time=0.025,
    )

    assert run["time_series"][-1][0] == pytest.approx(0.025)
    assert run["metrics"]["stopping_reason"] == "total_time"
    assert run["metrics"]["time_to_threshold_s"] is None


def test_run_simulation_returns_trajectory_and_metrics():
    run = run_simulation(threshold=0.2)

    assert len(run["time_series"]) == 1
    assert run["metrics"] == {
        "stopping_reason": "threshold",
        "final_time_s": 0.0,
        "time_to_threshold_s": 0.0,
        "equilibrium_crossings": 0,
        "max_recorded_speed_m_s": 0.0,
    }


def test_dragging_mass_restarts_simulation_from_release_position():
    results = simulate_spring()
    animation = animate_spring(results)
    figure = animation._fig
    axis = figure.axes[0]
    figure.canvas.draw()

    block = axis.patches[0]
    current_center = block.get_x() + block.get_width() / 2
    press_x, press_y = axis.transData.transform((current_center, 0))
    figure.canvas.callbacks.process(
        "button_press_event",
        MouseEvent("button_press_event", figure.canvas, press_x, press_y, button=1),
    )

    target_center = 2.0
    target_x, target_y = axis.transData.transform((target_center, 0))
    figure.canvas.callbacks.process(
        "motion_notify_event",
        MouseEvent("motion_notify_event", figure.canvas, target_x, target_y, button=1),
    )
    figure.canvas.callbacks.process(
        "button_release_event",
        MouseEvent("button_release_event", figure.canvas, target_x, target_y, button=1),
    )

    animation._func(None)

    assert "Position: 0.2000 m" in axis.texts[0].get_text()
    assert "Velocity: 0.0000 m/s" in axis.texts[0].get_text()

    animation.event_source.stop()
    plt.close(figure)


@pytest.mark.parametrize(
    "parameters",
    [
        {"mass": 0},
        {"spring_k": 0},
        {"damping_c": -1},
        {"time_step": 0},
        {"threshold": 0},
        {"total_time": 0},
        {"minimum_peak_speed_m_s": -0.1},
    ],
)
def test_rejects_invalid_parameters(parameters):
    with pytest.raises(ValueError):
        simulate_spring(**parameters)
        