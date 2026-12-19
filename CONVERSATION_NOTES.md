# 具身智能起步笔记与主机迁移清单

> 整理自 2026-12-19 的入门规划与 Mac 环境搭建对话，方便切换到 RTX 5070 Ti 主机后无缝继续。

---

## 1. 背景与目标定位

- **背景**：本科机械，海外人工智能硕士，预计 **2027 年 11 月毕业**
- **硬件**：主力机 **RTX 5070 Ti（16GB，Blackwell / `sm_120`）** + **Mac（Apple Silicon，当前起步设备）**
- **偏好**：先从仿真切入；优先稳拿 Offer；不排斥 C++ / Linux / ROS 2 / 底层工程
- **主攻目标岗位**：
  - **主力投递（命中率最高、最稳）**：机器人软件 / 系统工程师（C++ + ROS 2）、具身仿真工程师（Isaac Sim/Lab、MuJoCo）、模型部署 / 推理优化工程师（ONNX / TensorRT）
  - **顺带冲刺**：RL / 运动控制算法工程师（Sim-to-Real）、具身数据 / 评测管线工程师

---

## 2. 倒推时间线（2026.12 → 2027.11 毕业）

1. **2026.12 – 2027.01（工程底座）**
   - Ubuntu 24.04、Git、CMake、现代 C++、URDF/TF、正逆运动学、PD 控制
   - 跑通 MuJoCo + ROS 2 Jazzy + Isaac Lab 官方案例
2. **2027.02 – 2027.04（2 个核心仿真 + 工程项目）**
   - **项目 1（核心招牌）**：`Isaac Lab`（PPO + Domain Randomization + 消融实验）→ 导出 `ONNX / TensorRT` → `C++ + ROS 2` 实时推理节点 → `MuJoCo` 做 Sim-to-Sim 闭环验证（记录延迟 ms、频率抖动、扰动成功率）
   - **项目 2（拓宽岗位面）**：在 `MuJoCo / ManiSkill / LIBERO` 上搭建批量数据生成与自动化评测平台，对比 `ACT / Diffusion Policy` 与 `ONNX / TensorRT` 加速前后表现
3. **2027.05 – 2027.06（面试冲刺 + 实习机会）**
   - LeetCode 高频中等题（约 150 题）
   - C++、ROS 2、机器人学（雅可比/奇异点/PD/动力学概念）、PPO/IL/Sim-to-Real/ONNX/TensorRT 八股
   - 整理 GitHub + 演示视频 + 简历；有条件尽量贴合导师课题或实验室真机
4. **2027.07 – 2027.10（集中投递）**
   - 提前批 + 正式批（注意核对目标企业对海外硕士 2027.11 毕业时间的应届生认定窗口）

---

## 3. RTX 5070 Ti 主机环境避坑清单（Ubuntu）

> **Blackwell（`sm_120`）架构必须使用较新版本软件栈：**

- [ ] **系统**：推荐原生双系统 **Ubuntu 24.04 LTS**（比 WSL2 稳定，内核对新硬件兼容更好）
- [ ] **NVIDIA 驱动**：**580+ 分支**（如 `nvidia-driver-580-open` 或更新版本），装完用 `nvidia-smi` 验证
- [ ] **PyTorch**：**2.7.0+**（CUDA 12.8+ / 13.x；旧版 PyTorch 2.5 会报 `no kernel image is available`）
- [ ] **仿真器**：**Isaac Sim 5.1+（或最新 6.x）+ Isaac Lab**（不要装 4.5；**直接跳过 Isaac Gym**，已停止维护且不支持 `sm_120`）
- [ ] **ROS 2**：**ROS 2 Jazzy**（匹配 Ubuntu 24.04；先跑通 C++ 版 `talker/listener`，熟悉 `colcon build`）
- [ ] **远程工作流**：主机开 OpenSSH（异地加 Tailscale），Mac 用 VS Code Remote-SSH；仿真画面优先 headless 录 mp4，交互查看可用 Sunshine+Moonlight 或 NoMachine

---

## 4. 本仓库已完成的 Mac 起步项目

- **Conda 环境（Mac）**：`embodied`（Python 3.12.13、`mujoco 4.2.0`、`numpy 2.5.5`、`scipy 1.18.1`、`matplotlib 3.11.2`、`onnxruntime 1.32.0`、`cmake 4.3.4`）
- **文件**：
  - `two_link_arm.xml`：2 自由度机械臂 MJCF 模型
  - `pd_control_demo.py`：纯 PD vs PD + 重力补偿（`data.qfrc_bias`）对照脚本
  - `pd_response.png`：验证曲线（纯 PD 稳态误差 15.22° / 5.35°；加重力补偿后均降至 0.00°）
  - `README.md`：运行与小实验说明

### `two_link_arm.xml` 速读（按 SolidWorks 装配体理解）

| 标签 | 对应机械概念 | 作用 |
| --- | --- | --- |
| `<body>` | 局部坐标系 / 刚体零件 | 父子嵌套形成运动学树；子 `pos` 相对父原点 |
| `<geom>` | 实体几何 | 形状、尺寸、密度（自动算质量惯量）、碰撞 |
| `<joint>` | 运动副 / 铰链 | `hinge` 转动副，`axis="0 1 0"` 表示绕 Y 轴在 X-Z 平面摆动 |
| `<site>` | 参考点 / 标记点 | 无质量不碰撞（如绿色末端 `ee`） |
| `<actuator>` | 电机 | `<motor>` 为力矩输入，`ctrlrange` 为力矩饱和上限 |

装配树：
```text
worldbody（Z 轴朝上，重力 -9.81）
 └── pedestal（高 0.85m）
      └── link1（pos="0 -0.09 0.85"，长 0.45m，绕 Y 轴转动 joint1）
           └── link2（pos="0.45 -0.065 0"，长 0.35m，绕 Y 轴转动 joint2）
                └── ee（pos="0.35 0 0"，末端标记点）
```

> 碰撞说明：相邻连杆通过 `<contact><exclude ...>` 排除自碰撞；装饰圆盘设为 `mass="0.0" contype="0" conaffinity="0"`。Y 轴偏移 `-0.09` / `-0.065` 用于避免连杆叠在同一平面。

### `pd_control_demo.py` 速读

- **`compute_pd_torque()`**：`tau = kp * (q_des - data.qpos) - kd * data.qvel (+ data.qfrc_bias)`，最后 `np.clip` 模拟力矩饱和
- **`run_simulation()`**：通用仿真主循环：**读状态 → 算控制量 → 写 `data.ctrl` → `mujoco.mj_step(model, data)`**

---

## 5. 切到主机后的下一步学习顺序

1. **读完并动手改参数**：跑 `--kp 80 40 --kd 1.5 0.8` 观察欠阻尼振荡，对比 `mjpython pd_control_demo.py` 与 `--grav-comp`
2. **下一步练习**：给 2 自由度机械臂加 3D 目标点，用 `mujoco.mj_jacSite` 算雅可比矩阵实现数值逆运动学（IK）
3. **工程进阶**：换真实机械臂模型（如 UR5e / Franka Panda），用 **C++ + CMake** 重写控制循环
4. **上主机主项目**：搭建 Ubuntu 24.04 + ROS 2 Jazzy + Isaac Lab，正式开始项目 1（Sim-to-Sim + ONNX + C++/ROS 2 部署）
