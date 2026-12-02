# 将当前 hero.cpp 接入 Bevy/Talos

`hero_sim` 直接编译本项目 `src/hero.cpp`，保留 YOLO → Solver → Tracker → Adapter 的视觉循环与 `hero.control_hz` 控制线程。`SP_HERO_SIM` 仅替换设备接口、推理后端及仿真标定/可视化钩子。实机目标 `hero` 继续使用相机、CBoard 和原有 NPU 后端。

## 构建和启动

在本项目根目录执行：

```bash
./scripts/build_hero_sim.sh
```

分别打开两个终端：

```bash
# 终端一：启动本机已有 Bevy Hero 仿真器，采用本项目的场景配置
./scripts/run_daedalus_hero.sh
# 在仿真窗口按 1、2、3 选择场地；进入场景后按 F5 开启自瞄。
```

```bash
# 终端二：运行当前 hero.cpp
./scripts/run_hero_sim.sh
# 可选本地预览：
./scripts/run_hero_sim.sh configs/hero_sim.yaml --display=true
```

按 Ctrl+C 退出算法；预览窗口也可按 q。有限时长检查可用 `--duration=15`。`hero.control_hz: 0` 使用同步循环，默认 200 使用独立控制线程。

脚本默认复用 `/home/zh/Demo/simulation/` 中已编译的 Bevy Hero 程序。移动到其他机器时，设置 `HERO_SIM_BINARY` 为 `dge-hero-daedalus` 的绝对路径，设置 `DAEDALUS_DIR` 为通用仿真器目录。脚本补齐 Bevy 动态库与当前 Rust 工具链库的搜索路径。`DAEDALUS_CONFIG` 可替换场景 TOML。

OpenVINO 使用 ABI-1 C++ Runtime。本机 `.deps/openvino-cpp` 是指向已有 DGE 仿真依赖的符号链接；其他机器可安装系统 OpenVINO，或设置 `HERO_OPENVINO_DIR=/path/to/openvino/runtime/cmake`。仿真构建不需要 CIX NOE、相机 SDK 或串口开发库。

## 配置和接口

- `configs/hero_sim.yaml`：算法配置。`simulation.bullet_speed: 11.0`、`hero.launch_delay: 0`、`hero.min_interval: 1.0` 以及重力/阻力与 `configs/hero_sim.toml` 对齐。改变场景弹道时要同步修改算法配置。
- 仿真使用 CPU/OpenVINO YOLOv8 和项目中的 `assets/yolov8.xml/.bin`。目标跟踪、优先级和英雄控制器来自这次提供的源码。NPU 的 `.cix` 文件不能直接在本机 CPU 上运行；该测试不代表 NPU 推理性能。
- `simulation.ipc` 默认 `/tmp/talos_ipc`。同一前缀只能有一个控制客户端；Hero 和 MPC 应轮流接入。
- 每帧同步读取图像、姿态、内参及相机相对枪口外参。仿真 Solver 的参考原点是枪口，`imu_time_offset` 使用 0；这里不使用实机占位标定，也不把帧间空轮询当作断连。
- 输入姿态的世界坐标为前/左/上。控制 yaw/pitch 从 rad 转为 Talos 的 degree，pitch 保持向下为正；不重复施加仿真器内部的炮管安装偏角。
- 只有仿真器开启自瞄且数据新鲜时才允许控制。超时、关闭自瞄、仿真重启、无目标或退出时清除指令；跨仿真代次的旧结果不能下发。
- `simulation.mode` 可选 `auto_aim` 或 `outpost`，对应原入口的车辆/前哨站过滤。此模式由配置选择；Talos 当前只提供自瞄开关。当前协议没有真实出弹计数、射手就绪反馈和底盘速度遥测，保持计数不可用及底盘速度 0，不将命令脉冲计作确认命中。
- UDP 9870 兼容原 Hero Foxglove 桥接，9871 兼容原 Bevy 叠加插件。设置端口为 0 可关闭；`simulation.jsonl` 可记录逐控制周期诊断，输出文件必须尚不存在。

仿真中的自动射击已启用，`calibration_confirmed: false` 保持为仿真配置标记。实机入口继续检查该确认开关。

## 验证

```bash
ctest --test-dir build-hero-sim --output-on-failure
python3 tests/hero_sim_smoke.py
```

8 项 CTest 覆盖控制核心、原生 Solver/Tracker/Adapter 集成、Talos 握手/独占/重启/超时/射击清除、坐标转换与可视化、EKF 稳定性、空间关联、非旋转目标选板和捕获期漏检。集成测试由 CMake 生成红方、禁发、无暂丢保持的固定测试配置，避免用运行配置替代测试前提。

可用已知标定的配对视频图像测试完整检测流程：

```bash
python3 tests/hero_sim_smoke.py \
  --image='/path/to/demo.avi' --camera-config='/path/to/demo.yaml'
```

2026-12-01 在本机通过构建、4/4 CTest、空图像测试和真实录像图像测试，并在 Bevy 1v1 场景完成图像输入、检测跟踪、角度下发及仿真射击联调。运行证据保存在忽略目录 `build-hero-sim/validation/`；该记录不代表实机命中率。


## 静止目标稳定性修复（2026-12-01）

异步控制结果现在携带其源图像、姿态、目标状态与检测结果快照，预览使用配对快照的标定和姿态。叠加包包含源帧序号、仿真代次、图像时间与决策源图像时间；时间不匹配时不绘制未来装甲框。Foxglove 标注图像与框使用同一份源图像。Bevy 的实时渲染预览仍有采集、推理与 UDP 传输延迟；运动目标的未来装甲框也保留实际预测提前量。

装甲关联同时考虑观测视线、深度和法线方向，避免远距离正视装甲的法线抖动被当作换板。更新前检查先验新息，拒绝显著异常观测；更新若产生非有限状态或越界半径则回滚。跟踪器只将接受的观测计作发现目标。未确认换板前固定单板半径先验，不再因为一次虚假高角速度而放开半径估计。

当前仿真增加以下参数：

```yaml
ekf_initial_omega_std: 1.0  # rad/s，车辆初始化角速度标准差
hero:
  spin_rate_hysteresis: 0.3
  spin_confirm_frames: 3
  spin_exit_confirm_frames: 5
```

以 `spin_threshold: 1.5` 为中心，在不同视觉帧上连续 3 帧达到 1.8 rad/s 才进入旋转策略，连续 5 帧低于 1.2 rad/s 才退出。重复使用同一图像的 200 Hz 控制周期不累计确认帧数。未设置这些新增参数的配置保留原有初始化和切换默认行为。之前设置的 `min_hit_probability: 0.30`、`max_phase_std: 0.30`、`speed_std: 0.0` 保留。

日志补充相位标准差和控制角度；JSONL 诊断补充源帧时间、实际云台角度、角度误差、距离及半径，便于区分跟踪漂移、对准误差和预览延迟。

验证包含 5 项 CTest，以及空图像和真实录像图像的完整进程测试。新增稳定性回归覆盖 6 m 静止单板、1.5/2/3 px 高斯角点噪声、真实平移与 3 rad/s 旋转、旋转后停止、异常观测拒绝及重复图像下的策略切换。静止噪声场景均未丢锁，最大虚假角速度分别约为 0.82、0.95、1.16 rad/s；旋转后停止场景未丢锁，半径最大误差约 3.3 mm。真实录像测试同时验证非空预测包的图像和决策时间一致。

另在无遮挡的 Bevy 1v1 静止目标场景运行 25 秒，记录到 24 次仿真射击指令；稳定阶段云台与指令的最大角度偏差约为 yaw 0.17°、pitch 0.15°。这些数值属于本次仿真与合成回归，不表示所有场景的精度或实机命中率。证据在 `build-hero-sim/validation/stability-fix/`。


## 多机器人空间关联

Hero 当前直接调用原生 `tracker->track(armors, timestamp)`。此前的 TargetSelector、RMUL 优先级/拒射策略、身份保持与回退冷却已经撤回，对应旧配置及 `hero_target_lock_test` 不再生效。

保留的通用空间关联使用不随 EKF 协方差膨胀的绝对门限：视线横向误差以 0.03 m 归一化，结合深度和法线误差，总平方分数上限为 64。同一帧所有候选先对同一预测快照评分，每个估计装甲 ID 最多更新一次；不同装甲仍可分别更新。同编号相隔 0.6/1.2 m 的实体、重复检测和真实双板由 `hero_association_test` 覆盖。类别与位置高度重叠时，视觉仍缺少独立实例身份。

`[Hero][Track]` 记录源图像时间、会话、状态变化、接受/拒绝数量、关联分数、车心和速度。`[Hero][Jump]` 在相邻有效控制指令的 yaw 差达到 0.06 rad 或 pitch 差达到 0.035 rad 时记录，并给出指令间隔 `control_dt`、装甲 ID 变化、实际姿态及观测年龄。间隔包含禁控期，不能将跨间隔变化直接视为单控制周期跳动。JSONL 同时记录 `armor_id` 以区分同目标换板与目标会话切换。

## 通用选板与捕获稳定性（2026-12-02）

非旋转模式对同一目标的相邻装甲板增加朝向评分滞回：新板须优于当前板 `hero.plate_switch_hysteresis: 0.08` rad，并连续获得 `hero.plate_switch_confirm_frames: 3` 张新图像支持后切换。重复控制周期及 `temp_lost` 预测不能确认换板，暂丢会清除待确认记录。当前板无有效解或已背向时立即重新选板；目标会话变化会清除选板记录。旋转预测继续使用原有小陀螺窗口。

英雄配置的 `max_detect_lost_count: 2` 允许捕获期连续漏检两帧，并以 `max_detect_duration: 0.5` 秒限制同次捕获证据总时长。只有通过原有空间关联及 EKF 门控的观测计入五帧确认；捕获期不输出云台控制或射击。漏检超限、捕获超时均丢弃本次捕获，下次重新确认。未配置这些参数的其他机器人保留连续确认行为。

这些参数只处理同一目标的选板与捕获稳定性；目标获取仍直接使用原生 Tracker。EKF 的 Q/R、空间关联与已有射击窗口参数保持当前值。
