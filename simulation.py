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
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def read_parameters_from_csv(file_path):
    """
    Reads simulation parameters from a CSV file.
    The CSV file should have a header row with the following columns:
    mass, spring_k, damping_c, initial_position, initial_velocity, threshold,
    time_step, total_time
    """
    with open(file_path, mode='r') as csvfile:
        reader = csv.DictReader(csvfile)
        params = next(reader)  # Read the first row of parameters
        return {
            'mass': float(params['mass']),
            'spring_k': float(params['spring_k']),
            'damping_c': float(params['damping_c']),
            'initial_position': float(params['initial_position']),
            'initial_velocity': float(params['initial_velocity']),
            'threshold': float(params['threshold']),
            'time_step': float(params['time_step']),
            'total_time': float(params['total_time'])
        }


# equations used in the simulation are based on the second-order differential equation for a damped harmonic oscillator:   
# the equations are derived from Newton's second law, where the net force on the mass is equal to the mass times its acceleration. The forces acting on the mass are the spring force (Hooke's law) and the damping force (proportional to velocity). The resulting equation is solved numerically using a semi-implicit Euler method to update position and velocity over discrete time steps.

# physiscs equations:
# F_spring = -k * x 
# F_damping = -c * v
# F_net = F_spring + F_damping
# mass * acceleration = F_net
# mass * velocity' = F_net
# magnitude = sqrt(position^2 + (velocity / natural_frequency)^2)

# This simulation assumes a linear spring and linear damping. It stops when the
# threshold is met, total_time is reached, or an enabled speed peak exceeds its minimum.



def step_spring(position, velocity, mass, spring_k, damping_c, time_step):
    """Return next position, next velocity, and current acceleration."""
    acceleration = -(spring_k * position + damping_c * velocity) / mass
    next_velocity = velocity + acceleration * time_step
    next_position = position + next_velocity * time_step
    return next_position, next_velocity, acceleration


def run_simulation(
    mass=55.0,                 # kg
    spring_k=1000.0,           # spring stiffness, N/m
    damping_c=100.0,           # damping coefficient, N*s/m
    initial_position=0.1,      # m
    initial_velocity=0.0,      # m/s
    threshold=0.001,           # motion magnitude threshold, m
    time_step=0.001,           # time step, s
    total_time=60.0,           # total simulation time, s
    stop_at_max_velocity=False,
    minimum_peak_speed_m_s=0.5  # optional minimum speed peak, m/s
):
    if mass <= 0 or spring_k <= 0 or damping_c < 0:
        raise ValueError("Mass and spring stiffness must be positive; damping cannot be negative.")
    if time_step <= 0 or threshold <= 0 or total_time <= 0:
        raise ValueError("Time step, threshold, and total time must be positive.")
    if minimum_peak_speed_m_s < 0:
        raise ValueError("Minimum peak speed cannot be negative.")

    natural_frequency = math.sqrt(spring_k / mass)

    position = initial_position
    velocity = initial_velocity
    time = 0.0
    results = []
    stopping_reason = None

    while True:
        _, _, acceleration = step_spring(
            position, velocity, mass, spring_k, damping_c, time_step
        )

        # Normalize velocity by natural frequency so the combined
        # motion magnitude has units of position (meters).
        magnitude = math.sqrt(
            position**2 + (velocity / natural_frequency)**2
        )

        results.append((time, position, velocity, acceleration, magnitude))

        if magnitude < threshold:
            stopping_reason = "threshold"
            break

        remaining_time = total_time - time
        if remaining_time <= 0:
            stopping_reason = "total_time"
            break

        step_size = min(time_step, remaining_time)
        if stop_at_max_velocity:
            next_position, next_velocity, _ = step_spring(
                position, velocity, mass, spring_k, damping_c, step_size
            )
            next_acceleration = -(
                spring_k * next_position + damping_c * next_velocity
            ) / mass
            if velocity * acceleration >= 0 and next_velocity * next_acceleration < 0:
                predicted_peak_speed = max(abs(velocity), abs(next_velocity))
                if predicted_peak_speed >= minimum_peak_speed_m_s:
                    stopping_reason = "maximum_velocity"
                    break

        position, velocity, _ = step_spring(
            position, velocity, mass, spring_k, damping_c, step_size
        )
        time = total_time if step_size == remaining_time else time + step_size

    time_to_threshold = time if stopping_reason == "threshold" else None
    metrics = {
        "stopping_reason": stopping_reason,
        "final_time_s": time,
        "time_to_threshold_s": time_to_threshold,
        "equilibrium_crossings": count_equilibrium_crossings(results),
        "max_recorded_speed_m_s": max(abs(row[2]) for row in results),
    }
    return {"time_series": results, "metrics": metrics}


def simulate_spring(
    mass=55.0,
    spring_k=1000.0,
    damping_c=100.0,
    initial_position=0.1,
    initial_velocity=0.0,
    threshold=0.001,
    time_step=0.001,
    total_time=60.0,
    stop_at_max_velocity=False,
    minimum_peak_speed_m_s=0.5,
):
    """Return only the simulation time series for callers that do not need metrics."""
    return run_simulation(
        mass=mass,
        spring_k=spring_k,
        damping_c=damping_c,
        initial_position=initial_position,
        initial_velocity=initial_velocity,
        threshold=threshold,
        time_step=time_step,
        total_time=total_time,
        stop_at_max_velocity=stop_at_max_velocity,
        minimum_peak_speed_m_s=minimum_peak_speed_m_s,
    )["time_series"]


def plot_results(results):
    times, positions, velocities, accelerations, magnitudes = zip(*results)

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.plot(times, positions)
    plt.title("Position vs Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Position (m)")

    plt.subplot(2, 2, 2)
    plt.plot(times, velocities)
    plt.title("Velocity vs Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Velocity (m/s)")

    plt.subplot(2, 2, 3)
    plt.plot(times, accelerations)
    plt.title("Acceleration vs Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Acceleration (m/s^2)")

    plt.subplot(2, 2, 4)
    plt.plot(times, magnitudes)
    plt.title("Magnitude vs Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Magnitude (m)")

    plt.tight_layout()
    plt.show()


def _results_array(results):
    data = np.asarray(results, dtype=float)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] != 5:
        raise ValueError("Simulation results must be a non-empty array with five columns.")
    return data


def _equilibrium_crossing_counts(positions):
    positions = np.asarray(positions, dtype=float)
    counts = np.zeros(positions.size, dtype=int)
    previous_nonzero_sign = 0.0
    for index, position in enumerate(positions):
        sign = np.sign(position)
        if sign != 0:
            if previous_nonzero_sign != 0 and sign != previous_nonzero_sign:
                counts[index] = 1
            previous_nonzero_sign = sign
    return np.cumsum(counts)


def count_equilibrium_crossings(results):
    data = _results_array(results)
    return int(_equilibrium_crossing_counts(data[:, 1])[-1])


def plot_scenario(results, scenario_name, color):
    data = _results_array(results)
    times, positions, velocities = data[:, 0], data[:, 1], data[:, 2]

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(times, positions, color=color, label="Position")
    axes[0].set_title("Position vs. time")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Position (m)")
    axes[0].legend()

    axes[1].plot(times, velocities, color=color, label="Velocity")
    axes[1].set_title("Velocity vs. time")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Velocity (m/s)")
    axes[1].legend()

    axes[2].plot(positions, velocities, color=color, label="Motion path")
    axes[2].scatter(positions[0], velocities[0], color=color, marker="o", label="Start")
    axes[2].scatter(positions[-1], velocities[-1], color=color, marker="X", label="Stop")
    axes[2].set_title("Velocity vs. position")
    axes[2].set_xlabel("Position (m)")
    axes[2].set_ylabel("Velocity (m/s)")
    axes[2].legend()

    for axis in axes:
        axis.grid(True, alpha=0.3)
    figure.suptitle(f"{scenario_name}: damped mass-spring response")
    figure.tight_layout()
    return figure


def animate_scenario(results, scenario_name, color):
    data = _results_array(results)
    times, positions, velocities = data[:, 0], data[:, 1], data[:, 2]
    event_counts = _equilibrium_crossing_counts(positions)

    maximum_displacement = max(float(np.max(np.abs(positions))), 0.05)
    anchor_x = 0.15
    equilibrium_center = 1.8
    position_scale = 1.5
    block_width = 0.28
    block_height = 0.28
    spring_coils = 9
    spring_amplitude = 0.065

    figure, (system_axis, history_axis) = plt.subplots(
        1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 1.4]}
    )
    figure.set_dpi(80)
    figure.suptitle(f"{scenario_name}: mass-spring motion")

    system_axis.set_title("System motion")
    system_axis.set_xlim(
        0,
        equilibrium_center + position_scale * maximum_displacement + block_width + 0.25,
    )
    system_axis.set_ylim(-0.45, 0.45)
    system_axis.set_aspect("equal", adjustable="box")
    system_axis.set_yticks([])
    system_axis.set_xlabel("Horizontal position (schematic)")
    system_axis.axhline(-0.2, color="0.55", linewidth=2)
    system_axis.plot([0.08, 0.08], [-0.3, 0.3], color="black", linewidth=4)

    initial_center = equilibrium_center + position_scale * positions[0]
    block = plt.Rectangle(
        (initial_center - block_width / 2, -block_height / 2),
        block_width,
        block_height,
        color=color,
    )
    system_axis.add_patch(block)
    mass_label = system_axis.text(
        initial_center, 0, "Mass", color="white", ha="center", va="center"
    )
    spring, = system_axis.plot([], [], color="dimgray", linewidth=2)
    status = system_axis.text(
        0.02, 0.98, "", transform=system_axis.transAxes, va="top"
    )

    history_axis.set_title("Position history")
    history_axis.set_xlim(times[0], times[-1] if times[-1] > times[0] else 1.0)
    history_axis.set_ylim(-1.1 * maximum_displacement, 1.1 * maximum_displacement)
    history_axis.set_xlabel("Time (s)")
    history_axis.set_ylabel("Position (m)")
    history_axis.grid(True, alpha=0.3)
    history_axis.plot(times, positions, color=color, alpha=0.25, label="Full history")
    history_line, = history_axis.plot([], [], color=color, linewidth=2, label="Elapsed history")
    current_point, = history_axis.plot([], [], marker="o", color=color)
    history_axis.legend(loc="upper right")

    frame_step = max(1, int(np.ceil((len(data) - 1) / 89)))
    frame_indices = np.arange(0, len(data), frame_step)
    if frame_indices[-1] != len(data) - 1:
        frame_indices = np.append(frame_indices, len(data) - 1)

    def update(frame):
        result_index = int(frame_indices[frame])
        center = equilibrium_center + position_scale * positions[result_index]
        block.set_x(center - block_width / 2)
        mass_label.set_x(center)

        spring_end = center - block_width / 2
        spring_x = np.linspace(anchor_x, spring_end, spring_coils * 2 + 1)
        spring_y = np.zeros(spring_x.size)
        spring_y[1:-1] = np.where(
            np.arange(1, spring_x.size - 1) % 2,
            spring_amplitude,
            -spring_amplitude,
        )
        spring.set_data(spring_x, spring_y)

        current_time = times[result_index]
        current_position = positions[result_index]
        history_line.set_data(times[: result_index + 1], positions[: result_index + 1])
        current_point.set_data([current_time], [current_position])
        status.set_text(
            f"Time: {current_time:.2f} s\n"
            f"Position: {current_position:.4f} m\n"
            f"Velocity: {velocities[result_index]:.4f} m/s\n"
            f"Equilibrium crossings: {event_counts[result_index]}"
        )
        return block, mass_label, spring, status, history_line, current_point

    return FuncAnimation(
        figure,
        update,
        frames=len(frame_indices),
        interval=1000 / 30,
        repeat=False,
        blit=False,
        cache_frame_data=False,
    )


def animate_spring(
    results,
    mass=55.0,
    spring_k=1000.0,
    damping_c=100.0,
    threshold=0.001,
    time_step=0.001,
    total_time=60.0,
    stop_at_max_velocity=False,
    minimum_peak_speed_m_s=0.5,
):
    if not results:
        raise ValueError("Simulation results cannot be empty.")

    def frame_indices_for(simulation_results):
        frame_step = 1
        if len(simulation_results) > 1:
            frame_dt = simulation_results[1][0] - simulation_results[0][0]
            if frame_dt > 0:
                frame_step = max(1, round((1 / 30) / frame_dt))

        indices = list(range(0, len(simulation_results), frame_step))
        if indices[-1] != len(simulation_results) - 1:
            indices.append(len(simulation_results) - 1)
        return indices

    figure, axis = plt.subplots(figsize=(9, 4))
    axis.set_title("Damped Mass-Spring Motion")
    axis.set_xlim(-0.1, 2.8)
    axis.set_ylim(-0.5, 0.5)
    axis.set_aspect("equal", adjustable="box")
    axis.axis("off")

    anchor_x = 0.1
    equilibrium_center = 1.6
    position_scale = 2.0
    block_width = 0.3
    block_height = 0.3
    spring_amplitude = 0.07
    spring_coils = 10

    axis.plot([0, 0], [-0.3, 0.3], color="black", linewidth=5)
    axis.plot([0.1, 2.5], [-0.2, -0.2], color="gray", linewidth=2)
    block = plt.Rectangle(
        (
            equilibrium_center + position_scale * results[0][1] - block_width / 2,
            -block_height / 2,
        ),
        block_width,
        block_height,
        color="steelblue",
    )
    axis.add_patch(block)
    spring, = axis.plot([], [], color="dimgray", linewidth=2)
    label = axis.text(
        0.12, 0.36, "Drag the mass horizontally, then release to restart.", fontsize=11
    )
    mass_label = axis.text(
        equilibrium_center + position_scale * results[0][1],
        0,
        f"{mass:g} kg",
        color="white",
        ha="center", va="center",
    )

    state = {
        "results": results,
        "frame_indices": frame_indices_for(results),
        "frame": 0,
        "position": results[0][1],
        "dragging": False,
    }

    def draw_mass(position, time, velocity):
        center = equilibrium_center + position_scale * position
        block.set_x(center - block_width / 2)
        mass_label.set_x(center)

        spring_end = center - block_width / 2
        spring_x = [anchor_x]
        spring_y = [0.0]
        for point in range(1, spring_coils * 2):
            spring_x.append(
                anchor_x + (spring_end - anchor_x) * point / (spring_coils * 2)
            )
            spring_y.append(spring_amplitude if point % 2 else -spring_amplitude)
        spring_x.append(spring_end)
        spring_y.append(0.0)
        spring.set_data(spring_x, spring_y)
        label.set_text(
            f"Time: {time:.2f} s   Position: {position:.4f} m   "
            f"Velocity: {velocity:.4f} m/s   (drag mass to restart)"
        )

    def update(_):
        if state["dragging"]:
            return block, spring, label, mass_label

        if state["frame"] >= len(state["frame_indices"]):
            animation.event_source.stop()
            return block, spring, label, mass_label

        result_index = state["frame_indices"][state["frame"]]
        state["frame"] += 1
        time, position, velocity, acceleration, magnitude = state["results"][result_index]
        state["position"] = position
        draw_mass(position, time, velocity)
        return block, spring, label, mass_label

    def on_press(event):
        if (
            event.inaxes is axis
            and event.button == 1
            and block.contains(event)[0]
        ):
            state["dragging"] = True
            animation.event_source.stop()

    def on_motion(event):
        if not state["dragging"] or event.inaxes is not axis or event.xdata is None:
            return

        center = min(max(event.xdata, equilibrium_center - 0.7), equilibrium_center + 0.7)
        position = (center - equilibrium_center) / position_scale
        state["position"] = position
        draw_mass(position, 0.0, 0.0)
        figure.canvas.draw_idle()

    def on_release(_):
        if not state["dragging"]:
            return

        state["dragging"] = False
        state["results"] = simulate_spring(
            mass=mass,
            spring_k=spring_k,
            damping_c=damping_c,
            initial_position=state["position"],
            initial_velocity=0.0,
            threshold=threshold,
            time_step=time_step,
            total_time=total_time,
            stop_at_max_velocity=stop_at_max_velocity,
            minimum_peak_speed_m_s=minimum_peak_speed_m_s,
        )
        state["frame_indices"] = frame_indices_for(state["results"])
        state["frame"] = 0
        animation.event_source.start()

    animation = FuncAnimation(
        figure,
        update,
        frames=None,
        interval=1000 / 30,
        repeat=False,
        blit=False,
        cache_frame_data=False,
    )
    figure.canvas.mpl_connect("button_press_event", on_press)
    figure.canvas.mpl_connect("motion_notify_event", on_motion)
    figure.canvas.mpl_connect("button_release_event", on_release)
    return animation


def main():
    parameters = read_parameters_from_csv(
        Path(__file__).with_name("simulation_parameters.txt")
    )
    run = run_simulation(**parameters, stop_at_max_velocity=True)
    results = run["time_series"]

    print(f"Results for mass = {parameters['mass']:g} kg")
    print(
        "Time (s) | Position (m) | Velocity (m/s) | "
        "Acceleration (m/s^2) | Magnitude (m)"
    )
    print("-" * 82)

    for index, (time, position, velocity, acceleration, magnitude) in enumerate(results):
        if index % 100 == 0 or index == len(results) - 1:
            print(
                f"{time:8.3f} | {position:12.6f} | {velocity:14.6f} | "
                f"{acceleration:20.6f} | {magnitude:12.6f}"
            )

    print(f"Stopping reason: {run['metrics']['stopping_reason']}")
    print(f"Equilibrium crossings: {run['metrics']['equilibrium_crossings']}")
    animation = animate_spring(
        results,
        mass=parameters["mass"],
        spring_k=parameters["spring_k"],
        damping_c=parameters["damping_c"],
        threshold=parameters["threshold"],
        time_step=parameters["time_step"],
        total_time=parameters["total_time"],
        stop_at_max_velocity=True,
    )
    plot_results(results)
    return run


if __name__ == "__main__":
    main()
                