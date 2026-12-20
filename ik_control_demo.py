"""Minimal MuJoCo 2-DOF arm numerical IK demo using mj_jacSite (DLS).

Usage:
  # 1. Headless run (prints IK error in mm and saves ik_response.png)
  python ik_control_demo.py --headless

  # 2. Interactive 3D viewer (green ee ball chases the red target ball)
  python ik_control_demo.py

  # 3. Pass a custom target [x, z] in the arm's X-Z plane
  python ik_control_demo.py --target 0.50 1.25
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import numpy as np


MODEL_PATH = Path(__file__).with_name("two_link_arm.xml")
EE_PLANE_Y = -0.155  # link1 (-0.09) + link2 (-0.065)

DEFAULT_TARGETS = np.array(
    [
        [0.55, EE_PLANE_Y, 1.15],
        [0.35, EE_PLANE_Y, 1.35],
        [0.65, EE_PLANE_Y, 0.65],
        [0.25, EE_PLANE_Y, 0.50],
    ]
)


def solve_ik_dls(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ee_id: int,
    target_pos: np.ndarray,
    q_init: np.ndarray | None = None,
    damping: float = 0.05,
    step_size: float = 0.8,
    max_iters: int = 100,
    tol: float = 1e-4,
) -> tuple[np.ndarray, float, int]:
    """Solve numerical IK with Damped Least Squares using mujoco.mj_jacSite.

    Returns (q_sol, pos_err_m, iters_used).
    """
    ik_data = mujoco.MjData(model)
    ik_data.qpos[:] = data.qpos if q_init is None else q_init
    mujoco.mj_forward(model, ik_data)

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    q_min = model.jnt_range[:, 0]
    q_max = model.jnt_range[:, 1]

    err_xz = np.zeros(2)
    iters = 0
    for iters in range(1, max_iters + 1):
        ee_pos = ik_data.site_xpos[ee_id]
        err_xz = (target_pos - ee_pos)[[0, 2]]
        if np.linalg.norm(err_xz) < tol:
            break

        # Compute translational Jacobian of the end-effector site (3 x nv)
        mujoco.mj_jacSite(model, ik_data, jacp, jacr, ee_id)

        # This 2-DOF arm only moves in the X-Z plane, so take rows [x, z] -> (2 x 2)
        J = jacp[[0, 2], :]

        # Damped Least Squares: dq = J^T (J J^T + lambda^2 I)^-1 * err
        JJt = J @ J.T + (damping**2) * np.eye(2)
        dq = J.T @ np.linalg.solve(JJt, err_xz)

        ik_data.qpos[:] = np.clip(ik_data.qpos + step_size * dq, q_min, q_max)
        mujoco.mj_forward(model, ik_data)

    pos_err = float(np.linalg.norm((target_pos - ik_data.site_xpos[ee_id])[[0, 2]]))
    return ik_data.qpos.copy(), pos_err, iters


def compute_pd_torque(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q_des: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
) -> np.ndarray:
    """PD + gravity/Coriolis compensation torque with actuator saturation."""
    tau = kp * (q_des - data.qpos) - kd * data.qvel + data.qfrc_bias
    return np.clip(tau, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])


def run_headless(
    targets: np.ndarray,
    dwell_time: float,
    kp: np.ndarray,
    kd: np.ndarray,
    out_path: Path,
) -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")

    data.qpos[:] = np.array([0.8, -0.4])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # Pre-solve IK for each target using the previous solution as warm start
    q_targets = []
    q_seed = data.qpos.copy()
    print("=== Jacobian IK Solutions (mj_jacSite + DLS) ===")
    for i, target in enumerate(targets):
        q_sol, ik_err, iters = solve_ik_dls(model, data, ee_id, target, q_init=q_seed)
        q_targets.append(q_sol)
        q_seed = q_sol
        print(
            f"  target[{i}] = ({target[0]:.2f}, {target[1]:.3f}, {target[2]:.2f}) m -> "
            f"q = [{np.degrees(q_sol[0]):6.2f}, {np.degrees(q_sol[1]):6.2f}] deg "
            f"(IK err={ik_err * 1000:.3f} mm, {iters} iters)"
        )

    steps_per_target = int(dwell_time / model.opt.timestep)
    total_steps = steps_per_target * len(targets)

    t_log = np.zeros(total_steps)
    ee_log = np.zeros((total_steps, 3))
    err_log_mm = np.zeros(total_steps)

    print("\n=== Closed-Loop Tracking (PD + Gravity Comp) ===")
    for i, target in enumerate(targets):
        q_des = q_targets[i]
        for k in range(steps_per_target):
            idx = i * steps_per_target + k
            data.ctrl[:] = compute_pd_torque(model, data, q_des, kp, kd)
            mujoco.mj_step(model, data)

            t_log[idx] = data.time
            ee_pos = data.site_xpos[ee_id]
            ee_log[idx] = ee_pos
            err_log_mm[idx] = np.linalg.norm(target - ee_pos) * 1000.0

        end_idx = (i + 1) * steps_per_target - 1
        final_ee = ee_log[end_idx]
        print(
            f"  target[{i}]: final ee = ({final_ee[0]:.3f}, {final_ee[1]:.3f}, {final_ee[2]:.3f}) m, "
            f"err = {err_log_mm[end_idx]:.2f} mm"
        )

    save_plot(t_log, ee_log, err_log_mm, targets, out_path)


def save_plot(
    t_log: np.ndarray,
    ee_log: np.ndarray,
    err_log_mm: np.ndarray,
    targets: np.ndarray,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))

    # Left: X-Z end-effector path
    ax = axes[0]
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(0.80 * np.cos(theta), 0.85 + 0.80 * np.sin(theta), "--", color="gray", alpha=0.5, label="Max reach (0.80 m)")
    ax.plot(0.10 * np.cos(theta), 0.85 + 0.10 * np.sin(theta), ":", color="gray", alpha=0.5, label="Min reach (0.10 m)")
    ax.plot(ee_log[:, 0], ee_log[:, 2], color="#1f77b4", linewidth=1.8, label="EE path")
    ax.scatter(targets[:, 0], targets[:, 2], color="#d62728", s=80, zorder=5, label="Targets")
    for i, target in enumerate(targets):
        ax.annotate(f"T{i}", (target[0], target[2]), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.scatter([0.0], [0.85], color="black", s=60, marker="s", label="Base (joint1)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title("End-Effector Path (X-Z Plane)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)

    # Right: Position error vs time
    ax2 = axes[1]
    ax2.plot(t_log, err_log_mm, color="#2ca02c", linewidth=1.6)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Position Error (mm)")
    ax2.set_title("EE Distance Error to Active Target")
    ax2.grid(True, alpha=0.3)

    fig.suptitle("MuJoCo 2-DOF Arm: Jacobian Numerical IK (mj_jacSite + DLS)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved plot to: {out_path}")


def draw_target_marker(viewer, target_pos: np.ndarray) -> None:
    """Draw a translucent red sphere at the active 3D target point."""
    viewer.user_scn.ngeom = 1
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[0],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.04, 0, 0],
        pos=target_pos,
        mat=np.eye(3).flatten(),
        rgba=[0.95, 0.18, 0.18, 0.75],
    )


def run_interactive(
    targets: np.ndarray,
    dwell_time: float,
    kp: np.ndarray,
    kd: np.ndarray,
) -> None:
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")

    data.qpos[:] = np.array([0.8, -0.4])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # Pre-solve IK for all targets so switching is instant and smooth
    q_targets = []
    q_seed = data.qpos.copy()
    for target in targets:
        q_sol, _, _ = solve_ik_dls(model, data, ee_id, target, q_init=q_seed)
        q_targets.append(q_sol)
        q_seed = q_sol

    print(
        f"Launching IK viewer with {len(targets)} target(s) "
        f"(switching every {dwell_time:.1f}s). Red ball = target, green ball = ee."
    )

    with mujoco.viewer.launch_passive(model, data) as viewer:
        start_wall = time.time()
        while viewer.is_running():
            step_start = time.time()
            idx = int((step_start - start_wall) / dwell_time) % len(targets)

            draw_target_marker(viewer, targets[idx])
            data.ctrl[:] = compute_pd_torque(model, data, q_targets[idx], kp, kd)
            mujoco.mj_step(model, data)
            viewer.sync()

            sleep_time = model.opt.timestep - (time.time() - step_start)
            if sleep_time > 0:
                time.sleep(sleep_time)


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo 2-DOF Arm Jacobian IK Demo")
    parser.add_argument("--headless", action="store_true", help="Run without viewer and save ik_response.png")
    parser.add_argument("--target", type=float, nargs=2, metavar=("X", "Z"), help="Single custom target (X, Z) in meters")
    parser.add_argument("--dwell", type=float, default=2.5, help="Seconds per target")
    parser.add_argument("--kp", type=float, nargs=2, default=[45.0, 25.0], help="Kp gains for [joint1, joint2]")
    parser.add_argument("--kd", type=float, nargs=2, default=[8.0, 4.0], help="Kd gains for [joint1, joint2]")
    args = parser.parse_args()

    targets = np.array([[args.target[0], EE_PLANE_Y, args.target[1]]]) if args.target else DEFAULT_TARGETS
    kp = np.array(args.kp, dtype=float)
    kd = np.array(args.kd, dtype=float)

    if args.headless:
        out_path = Path(__file__).with_name("ik_response.png")
        run_headless(targets, args.dwell, kp, kd, out_path)
    else:
        run_interactive(targets, args.dwell, kp, kd)


if __name__ == "__main__":
    main()
