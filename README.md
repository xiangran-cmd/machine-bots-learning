# 具身智能起步项目（Mac / 5070 Ti 主机通用）

完整路线图、RTX 5070 Ti（Blackwell）避坑清单和 `two_link_arm.xml` 速读笔记见 [CONVERSATION_NOTES.md](./CONVERSATION_NOTES.md)。

## 1. 激活环境

```bash
conda activate embodied
```

环境包含：`Python 3.12`、`mujoco`、`numpy`、`scipy`、`matplotlib`、`onnxruntime`、`cmake`。

## 2. 运行第一个 MuJoCo PD 控制 Demo

### 无界面验证 + 生成对比曲线图
```bash
python pd_control_demo.py --headless
```
运行后会对比 **纯 PD** 与 **PD + 重力补偿（`data.qfrc_bias`）**，输出稳态误差/超调，并保存 `pd_response.png`。

### 打开 3D 交互仿真窗口（macOS 需用 `mjpython`）
```bash
# 纯 PD（可以看到受重力影响产生稳态误差）
mjpython pd_control_demo.py

# PD + 重力补偿
mjpython pd_control_demo.py --grav-comp
```

## 3. 建议顺手做的 3 个小实验

1. 改 `--kp 80 40 --kd 2 1` 观察欠阻尼振荡和超调。
2. 改 `--kp 10 5 --kd 1 0.5` 观察纯 PD 在重力下的稳态下垂有多明显。
3. 打开 `two_link_arm.xml`，把 `motor1` / `motor2` 改成 `<position>` 执行器，体会力矩控制 vs 内置位置伺服的区别。
