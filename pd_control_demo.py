"""Minimal MuJoCo 2-DOF robot arm PD control demo.

Usage on macOS:
  # 1. Headless run (saves comparison plot and prints control metrics)
  python pd_control_demo.py --headless

  # 2. Interactive 3D viewer (macOS requires mjpython for passive viewer)
  mjpython pd_control_demo.py
  mjpython pd_control_demo.py --grav-comp
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import numpy as np


MODEL_PATH = Path(__file__).with_name("two_link_arm.xml")


def compute_pd_torque(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q_des: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    grav_comp: bool,
) -> np.ndarray:
    """Compute joint torques using PD control with optional gravity/Coriolis compensation."""
    err = q_des - data.qpos
    tau = kp * err - kd * data.qvel
    if grav_comp:
        tau = tau + data.qfrc_bias
    ctrl_min = model.actuator_ctrlrange[:, 0]
    ctrl_max = model.actuator_ctrlrange[:, 1]
    return np.clip(tau, ctrl_min, ctrl_max)


def run_simulation(
    duration: float,
    q_init: np.ndarray,
    q_des: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    grav_comp: bool,
) -> dict[str, np.ndarray]:
    """Run a headless rollout and return logged trajectories."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    data.qpos[:] = q_init
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    steps = int(duration / model.opt.timestep)
    t_log = np.zeros(steps)
    q_log = np.zeros((steps, model.nq))
    tau_log = np.zeros((steps, model.nu))
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")
    ee_log = np.zeros((steps, 3))

    for i in range(steps):
        tau = compute_pd_torque(model, data, q_des, kp, kd, grav_comp=grav_comp)
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)

        t_log[i] = data.time
        q_log[i] = data.qpos
        tau_log[i] = tau
        ee_log[i] = data.site_xpos[ee_id]

    return {"t": t_log, "q": q_log, "tau": tau_log, "ee": ee_log}


def print_metrics(label: str, logs: dict[str, np.ndarray], q_init: np.ndarray, q_des: np.ndarray) -> None:
    q = logs["q"]
    final_err = np.abs(q[-1] - q_des)
    step_sign = np.sign(q_des - q_init)
    overshoot_deg = np.maximum(0.0, np.max((q - q_des) * step_sign, axis=0)) * (180.0 / np.pi)
    print(f"\n[{label}]")
    for j in range(q.shape[1]):
        print(
            f"  joint{j + 1}: final={np.degrees(q[-1, j]):6.2f} deg "
            f"(target={np.degrees(q_des[j]):6.2f} deg), "
            f"steady-state err={np.degrees(final_err[j]):5.2f} deg, "
            f"overshoot={overshoot_deg[j]:5.2f} deg"
        )


def save_comparison_plot(
    pd_logs: dict[str, np.ndarray],
    gc_logs: dict[str, np.ndarray],
    q_des: np.ndarray,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = pd_logs["t"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True)

    for j in range(2):
        axes[j].plot(t, np.degrees(pd_logs["q"][:, j]), label="Pure PD", linewidth=1.8)
        axes[j].plot(t, np.degrees(gc_logs["q"][:, j]), label="PD + Gravity Comp", linewidth=1.8)
        axes[j].axhline(np.degrees(q_des[j]), color="black", linestyle="--", linewidth=1.0, label="Target")
        axes[j].set_ylabel(f"Joint {j + 1} (deg)")
        axes[j].grid(True, alpha=0.3)
        axes[j].legend(loc="lower right")

    axes[2].plot(t, gc_logs["tau"][:, 0], label="Motor 1 Torque (PD+GC)", linewidth=1.4)
    axes[2].plot(t, gc_logs["tau"][:, 1], label="Motor 2 Torque (PD+GC)", linewidth=1.4)
    axes[2].set_ylabel("Torque (N·m)")
    axes[2].set_xlabel("Time (s)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    fig.suptitle("MuJoCo 2-DOF Arm: Pure PD vs PD + Gravity Compensation", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved plot to: {out_path}")


def run_interactive(
    q_init: np.ndarray,
    q_des: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    grav_comp: bool,
) -> None:
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    data.qpos[:] = q_init
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    mode = "PD + Gravity Comp" if grav_comp else "Pure PD"
    print(f"Launching viewer ({mode}). Targets alternate every 3 seconds. Close window to exit.")

    targets = [
        q_des,
        np.array([0.0, 0.0]),
        np.array([-0.8, 0.9]),
    ]

    with mujoco.viewer.launch_passive(model, data) as viewer:
        start_wall = time.time()
        while viewer.is_running():
            step_start = time.time()
            idx = int((step_start - start_wall) / 3.0) % len(targets)
            tau = compute_pd_torque(model, data, targets[idx], kp, kd, grav_comp=grav_comp)
            data.ctrl[:] = tau
            mujoco.mj_step(model, data)
            viewer.sync()

            sleep_time = model.opt.timestep - (time.time() - step_start)
            if sleep_time > 0:
                time.sleep(sleep_time)


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo 2-DOF Arm PD Control Demo")
    parser.add_argument("--headless", action="store_true", help="Run without viewer and save plot")
    parser.add_argument("--grav-comp", action="store_true", help="Enable gravity compensation in viewer")
    parser.add_argument("--duration", type=float, default=4.0, help="Headless simulation duration (s)")
    parser.add_argument("--kp", type=float, nargs=2, default=[35.0, 18.0], help="Kp gains for [joint1, joint2]")
    parser.add_argument("--kd", type=float, nargs=2, default=[6.0, 3.0], help="Kd gains for [joint1, joint2]")
    args = parser.parse_args()

    q_init = np.array([1.2, 0.0])   # Start hanging downward
    q_des = np.array([0.2, -0.5])   # Command raised posture
    kp = np.array(args.kp, dtype=float)
    kd = np.array(args.kd, dtype=float)

    if args.headless:
        pd_logs = run_simulation(args.duration, q_init, q_des, kp, kd, grav_comp=False)
        gc_logs = run_simulation(args.duration, q_init, q_des, kp, kd, grav_comp=True)
        print_metrics("Pure PD", pd_logs, q_init, q_des)
        print_metrics("PD + Gravity Comp", gc_logs, q_init, q_des)
        out_path = Path(__file__).with_name("pd_response.png")
        save_comparison_plot(pd_logs, gc_logs, q_des, out_path)
    else:
        run_interactive(q_init, q_des, kp, kd, grav_comp=args.grav_comp)


if __name__ == "__main__":
    main()
