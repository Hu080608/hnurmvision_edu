// 配置：yaml 读取 + 默认值 + 校验（任何一项不合理都在启动时立刻报错，而不是运行到一半行为诡异）
#pragma once

#include "lightbar.hpp"
#include "viz.hpp"

#include <Eigen/Dense>
#include <array>
#include <vector>
#include <string>
#include <vector>

namespace rmaim {

struct CameraConfig {
  double fx = 1303.6753236814714;
  double fy = 1303.6753236814714;
  double cx = 720.0;
  double cy = 540.0;
  std::vector<double> dist;                       // 畸变系数（仿真里全 0）
  Eigen::Matrix3d R_camera2gimbal = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_camera2gimbal = Eigen::Vector3d::Zero();

  Eigen::Matrix3d K() const {
    Eigen::Matrix3d k;
    k << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0;
    return k;
  }
};

struct DetectorConfig {
  std::string model = "assets/armor_pose.onnx";
  int input_size = 768;
  int pad_gray = 114;          // letterbox 填充灰度（与训练时一致）
  double conf = 0.30;          // 全局置信度门槛
  double conf_small_digit = 0.30;  // 带数字的小板（1~5）门槛
  double min_box_w_px = 8.0;   // 框宽下限（原图像素），低于此视为噪声
  // ---- 仅用于"多板联合"的宽松门槛（不进主选板路径，避免影响静止/平移）----
  double conf_loose = 0.15;    // 宽松置信度：让半遮挡板/侧板也进候选
  double min_box_w_loose = 5.0;
  bool use_cuda = true;
  std::vector<int> ignore_classes{5, 6, 12, 13};  // 前哨站/基地装甲：不是自瞄目标
  // ---- ROI 二次检测（提高远距离/斜视/模糊时的检出率）----
  bool roi_enable = true;
  int roi_w = 512;        // ROI 宽（原图像素）；越小等效放大越大
  int roi_h = 384;
  int roi_full_every = 4; // 每 N 帧做一次全图检测（防止跟丢后无法重新捕获）
  double roi_margin = 90; // ROI 中心相对上次位置的余量（像素）
};

struct AimConfig {
  double pitch_zero_deg = 25.0;   // 指令 pitch=25° 时枪口水平（仿真装配决定）
  double pitch_calib_deg = 0.93;  // 安装/角点系统偏差标定常数（需实测标定）
  double bullet_speed_default = 25.0;
  double gravity = 9.81;

  double fire_angle_gate_deg = 0.60; // 预测角度误差小于它才开火
  double fire_range_gate_m = 18.0;
  double max_yaw_step_deg = 6.0;     // 单帧 yaw 指令限幅（防甩枪）
  // 收敛期（刚捕获/刚换靶）的瞄准点甩动速率上限（°/s）。
  // 曾经是 600°/s（"快点对准"），但实测换靶后会自我激振：甩得越快 → 观测角（云台姿态+像素角）
  // 越脏 → 模型预测越偏 → 越甩，持续 1.2 s 才停（results/p173_cool）。
  // 云台姿态与图像的时间对齐补偿（ms，正值 = 向更早取姿态）。
  // 实测（AIM_SLEW_TEST 强制甩动 + 静止靶，results/p175）：目标不动时观测方位却随云台速率线性偏移
  //   +100°/s → +3.17°，−100°/s → −2.76°  ⇒ 换算用的姿态比图像超前 ≈30 ms。
  // 后果：云台一动（换靶甩动时 150°/s）就产生 4.5° 的"假运动"，估计器把它当真目标去追 →
  // 越追越甩的正反馈，换靶后要 1 s 以上才收敛。这就是"换靶反应慢"的根因。
  double attitude_lag_ms = 30.0;
  double acquire_slew_dps = 600.0;
  double track_slew_dps = 250.0;
  double max_pitch_step_deg = 4.0;
  double aim_bias_u_px = 0.0;    // 瞄准像素偏置（标定用）
  double aim_bias_v_px = 32.0;   // 实测标定：3 m 处命中时板心在 v≈599
  double yaw_gain = -1.0;        // yaw 伺服方向（相机朝 -y 时为正反馈，故取负）
  double pitch_gain = 1.0;
  double fire_px_gate = 6.0;
  double ring_az_offset_deg = 0.0;  // 环中心方位角偏置（标定用）
  double lead_scale = 1.0;          // 提前量缩放：0=只瞄当前位置（零阶保持），1=全提前量
  bool ring_mode_enable = true;     // 是否启用"自转靶"策略
  double ring_radius = 0.212;       // 自转靶环半径（实测 /tf：0.212 m）
  double ring_omega = 2.0;          // 自转靶角速度（config.toml：2 rad/s）
  bool ring_predict = false;        // true=用余弦模型逐板预测(实测更差)；false=守驻留点
  // ---- 命中时刻对齐门控：只有"子弹到达时某块板正好在瞄准点"才开火 ----
  // 环工况开火模式（2档）：
  //   continuous = 默认：不做命中时刻判定，条件满足就一直发射
  //   impact     = 命中时刻对齐门控：只有"子弹到达时某块板会经过瞄准点"才开火
  //   （相位锁定点射 burst 已删除：实测明显更差）
  std::string ring_fire_mode = "continuous";
  bool ring_impact_gate = true;   // 兼容旧配置：ring_fire_mode 缺省时用它（false→continuous）
  double ring_gate_face_min = 0.55;   // 参与判据的板至少要"正对"到这个程度（框宽/历史最大框宽）
  double ring_gate_tol_scale = 1.0;   // 容差 = scale × 板半宽（1.0 = 板边，实测下限最稳）
  // ---- 落点高低测试/标定：统一俯仰微调（正=抬高枪口，因为 pitch_cmd 会减去它）----
  double pitch_trim_deg = 0.0;
  // 舵机滞后补偿：门控用"子弹到达时刻枪口会在哪"（fb + 角速度×time-to-hit）而不是"现在在哪"，
  // 让火控门限对控制循环频率/舵机滞后不敏感（docs/07 §32）
  bool servo_lead_comp = false;   // 实测：开启后射速下降（87.5 vs 92.3）
  double ring_gate_min_tol_deg = 0.35;// 容差下限（度），防止远距离时容差被算得过小
  double ring_gate_lead_ms = 0.0;      // 门控窗口的额外提前/延后（标定用，正=更早开火）
  double ring_dwell_scale = 0.0;    // 驻留点 = 中心 + scale×摆动半宽（实测最优 0.0 = 守环方位中心）
  // 环形策略：chase(追板，本轮默认最优) | dwell(守驻留点，旧默认) | follow | phase2 | ekf | ...
  // 实测（旋转靶，每轮 15 s）：dwell 17/27 DPS（轮均 ~22），chase 32~36（轮均 ~34）。
  // 原因：dwell 守在环上一点，板经过该点的时间只占一圈的 ~20%，所以命中率天然被封在 ~20%；
  // 追板则一直瞄准"当前这块板在命中时刻的位置"，可以连续开火（详见 docs/07 §37）。
  std::string ring_strategy = "chase";
  // ---- 追板（chase）参数：锁定一块板持续瞄准，转过一定角度后交接给下一块 ----
  // 思路（用户提出）：不要"守环上一点等板转过来"，而是追着一块板的预测位置连续打，
  // 等它转到侧面（框宽掉到 w_max 的这个比例）再交给相邻那块。
  // 理论上限：命中率从"板经过驻留点的时间占比 ~20%"提升到"板体可见且不太斜的占比"，
  // 即 DPS 天花板从 ~20 提到 60~90（见 docs/07 §37）。
  // ★ 交接阈值必须【高于】开火门限 ring_gate_face_min(0.55)：
  //   原来 0.45 < 0.55，存在 0.45~0.55 的死区——既不换板也不开火，白丢射频（实测射速从 8.2 掉到 5）。
  //   提前到 0.70 后，被追的板始终 ≥0.70 正对，开火门控几乎不阻塞。
  double chase_switch_face = 0.60;   // 实测最优区间 0.55~0.60（15 s 中位 56~63）；≥0.65 明显变差   // 当前板"正对度"低于它 → 交接
  // 候选板至少要这么正对才值得接。必须 ≥ 开火门限 ring_gate_face_min：
  // 否则交接过来的板可能 face<0.55 → 既追着又打不了（实测 face 门控单独挡掉 23% 的帧）。
  double chase_min_face = 0.55;
  // 提前量来源：true=环相位模型（bearing = center + hw·cos(ψ+k·90°)，ψ 由锁相环给，
  // 等效历史 = 整个 2.5 s 窗口，能精确跟住转向点）；false=该轨道的二次外推（退化路径）
  bool chase_phase_model = true;
  bool chase_quadratic = true;       // 相位模型不可用时退回二次外推
  // 追板开火的自洽性门控：|观测到的板方位 − 相位模型预测| 超过它就不开火。
  // 依据（results/p210_truth 真值分解）：22.5% 的射击因仿真器物理查询失败作废（无法改善），
  // 但另有 16% 打车体 + 6.6% 打环境 = 22.6% 是"瞄偏"；把这一段压掉，
  // 命中率就能从 55% 提到 ~71%（≈ 58~67 DPS，见 docs/07 §38）。
  // 实测：0.5/0.8/1.2° 三档扫描都未见收益（30~34，与基线持平），故默认基本关闭（4° ≈ 无效），
  // 只保留接口；真正有效的门控还需要找到能预测"打偏"的特征（见 docs/07 §38 的下一步）。
  double chase_max_resid_deg = 4.0;
  // 两个独立估计器（环相位模型 / 该板自身历史的二次外推）在同一命中时刻的分歧门控：
  // 它们分歧大 ⇒ 说明当前这块板的位置不可信 ⇒ 别浪费这一发（10 Hz 射频下每发都是机会）。
  // 实测：分歧 >1° 的那些射击命中率明显更低（docs/07 §38）。
  double chase_agree_gate_deg = 1.50;
  // 追板的预测器优先级：环相位方位模型（默认）> 该板自身二次外推；3D 环模型仅保留接口。
  // 注：工程路线【不使用 PnP】，Observation.pos = 方位单位向量 × 按框高反推的单目距离。
  // 实测（results/p216）：3D 环模型反而更差（27.1/14.9/27.2 vs 纯方位 40.1/40.1）。
  // 原因不是 PnP（工程路线本来就不用 PnP）：obs.pos = 方位 × 框高反推的单目距离，
  // 实测该测距 σ = 0.239 m、且系统性偏低 ~17%（真值 3.23 m vs 估计 2.68 m）——
  // 测距噪声比环半径 0.212 m 还大，用它拟合圆没有意义。这正是本工程坚持"角度空间瞄准"的理由。
  // 默认关闭，只保留接口。
  bool chase_use_3d = false;
  double chase_agree_fuse_deg = 0.80;   // 分歧小于它 → 两个估计器取平均（降方差）
  // 交接后禁射时长（这段时间瞄准点在赶路）。★默认 0（不禁射）。
  //   A/B 共 14 次 15 s（两个批次，第二批正反序交替以抵消位置偏差）：
  //     禁射 70 ms → 均值 50.3（56.2 / 51.7 / 43.3 / 48.5 / 47.2 / 49.1 / 56.2）
  //     禁射  0 ms → 均值 53.3（55.0 / 58.8 / 52.3 / 58.8 / 47.8 / 48.5 / 51.6）
  //   机理：射频上限是 10 Hz 速率限制器，禁射省不出射击机会，只会丢掉那些
  //   本来就有 ~45% 命中率的子弹（期望收益为正 → 禁射必然降 DPS）。
  //   （早先"70 ms 优于 20 ms"的结论来自单批 3 次，落在会话噪声内，已被这一批推翻。）
  double chase_freeze_ms = 0.0;
  // ---- 抑制"回摆过冲"（用户反馈：云台在交接回摆时容易过油）----
  // 每次交接瞄准点要从 +0.707h 跳到 −0.707h（≈6.6°）且方向反转，云台在反向点必然过冲。
  // ① 交接代价里加大"方位跳变"的权重 → 尽量交给【同侧】的板（跳变 2~4° 而不是 6.6°）；
  double chase_jump_penalty = 0.12;   // 实测 0.45 无收益（40.7 vs 43.0），保持原值
  // ② 瞄准点的加速度上限（°/s²）：把反向的方角磨圆，让伺服跟得上
  // 实测：加速度限制在 1200/20000 °/s² 下都更差（19~35 vs 40~45）——
  // 二阶整形在"到达"阶段会留下残余速度（反而制造过冲），且小幅修正被拖慢。默认关闭。
  double chase_accel_dps2 = 0.0;
  // ---- 平滑交接（抑制回摆过冲的根本办法）----
  // 症状：交接瞬间瞄准点从 +0.707h 跳到 −0.707h（≈6.6°）且方向反转，伺服在折返点过冲。
  // 做法：当前板的"正对度"从 blend_hi 掉到 blend_lo（=交接阈值）的过程中，
  //      瞄准点就按比例提前滑向下一块板 —— 把阶跃换成正比混合，伺服不再折返。
  double chase_blend_hi = 0.90;
  // ---- 锁相环 / 环参数的平滑率（直接决定"云台稳定性"）----
  // 原来 PLL 每帧以 0.5 的增益硬跟测量：ψ 的测量噪声几乎 1:1 传到瞄准点 → 云台抖。
  // ω 已知（ring_omega）+ 有前向预测，所以可以用更低增益把噪声滤掉，只慢跟相位。
  double ring_pll_gain = 0.30;      // 实测：0.30 比 0.50 抖动 -12%、DPS 略升
  double ring_stat_gain = 0.03;       // 实测：0.03 让 |指令−反馈| p90 从 0.82° 降到 0.69°
  // ---- 用"几何半宽"而不是"观测半宽"做方位外推 ----
  // 观测到的方位摆动幅度被系统性压缩（只有较正对的板才被检出）：
  //   实测 hw_obs ≈ 3.47°，几何值 atan(R/D) ≈ 4.5°，差 ~1°。
  // 而"板转到侧翼"时它其实在 ±4.5° —— 用 hw_obs 外推会少瞄 1°，
  // 正好等于板半宽的 70%，这是"板接近侧面时打偏"的主因。
  bool ring_aim_geo_hw = true;
  double ring_aim_hw_scale_max = 1.45;   // 几何半宽相对观测半宽的放大上限（防误判）
  // ---- 振幅自洽估计（不依赖框高测距）----
  // 几何关系：δ = h·√(1−face²)，其中 face 可以用【框宽】算（独立于方位的第二观测量）。
  // 于是每条观测都能反解 h_i = |δ_i| / √(1−face_w,i²)，取中位数即得振幅 ——
  // 既不用被选样偏差压小的 min/max，也不用偏低 17% 的框高测距。
  bool ring_amp_selfcal = true;
  double ring_amp_scale_min = 0.75;   // 相对观测半宽的下限（防误判）
  double ring_amp_scale_max = 1.60;   // 上限
  // ---- 环中心用"整圈均值"而不是"2.5 s 的 min/max 中点" ----
  // 2.5 s 短于一整圈（2π/ω=3.14 s），窗口覆盖不对称 → min/max 中点会偏；
  // 而一整圈里四块板走过相同的方位范围，检出的不对称在一个周期上互相抵消 → 均值无偏。
  bool ring_center_full_rev = true;
  double ring_center_win_s = 3.4;     // 一整圈 + 余量
  // ---- 环工况的"保持阈值"必须明显低于"进入阈值"（真正的滞回）----
  // 进入要求 el_std > 0.0020 rad；原来保持也用 0.0015 —— 俯仰抖动只要短暂跌到 0.086°
  // 就解闩，而重新上锁又要 2.2 s 历史 → 15 s 窗口里能丢掉 4.5 s（实测 results/p258）。
  // 保持阈值降到 0.0005 rad（0.029°），只挡住"完全没有俯仰摆动"的静止/平移靶。
  double ring_hold_el_std = 0.0005;
  double chase_blend_lo = 0.70;
  bool chase_blend = false;   // 实测（其它链路修好后）：开混合反而略差 —— 混合期间瞄准点在两板之间必然打空
  // 混合权重的每帧平滑系数：权重由"估计正对度"驱动，face 抖 ±0.05 → 权重抖 ±0.25
  // → 乘以两板方位间距(≈6.6°) 就是 ±1.6° 的瞄准抖动。必须把它平滑掉。
  double chase_blend_alpha = 0.12;
  // ---- 交接的滞回（治"交接抖动"）----
  // 实测：没有滞回时 15 s 内交接 5322 次（每秒 355 次！），59% 的瞄准跳变都发生在交接时刻，
  // 每次交接还会触发 20 ms 禁射 —— 这就是"云台不正常抖动"的直接来源。
  double chase_min_dwell_s = 0.25;    // 两次交接的最小间隔
  // ---- 近侧/远侧板判别（关键）----
  // 4 板环上永远有"方位相同、一近一远"的两块板（远侧板法向背对相机）。
  // 用 face=|sinψ| 或 w/w_max 都无法区分远近 —— 实测发现 17% 的非作废弹是瞄到了远侧板
  // （被瞄准板的距离 3.20 m vs 命中弹的 2.86 m），子弹穿过近侧打到车体上。
  // 但"绝对框宽"能区分：近侧板在同一时刻比远侧板宽约 12%（3.20/2.86）。
  // 做法：只在"框宽接近当前最大那档"的候选里选（跨轨道比较，不依赖任何绝对阈值）。
  // 实测：0.90 的"绝对框宽筛"和"正对度归一化筛"都更差（55.0 / 51.7 vs 无筛 56.9）——
  // 正对度让框宽从 70px 变到 0，把近/远那 12% 的差异淹没；归一化又会放大噪声误杀合法板。
  // 因此默认 0.0 = 关闭。远近判别需要更可靠的观测量（例如逐轨道的距离中位数）。
  double chase_near_w_ratio = 0.0;
  // range-based near/far (width failed): near 2.86m / far 3.20m -> ratio 1.06; 0=off
  // 实测：1.06 反而更差（40.7 vs 56.9）——单帧框高测距噪声 9% 压不住近/远那 12% 的差。默认关闭。
  double chase_near_rng_ratio = 0.0;
  double chase_switch_margin = 0.10;  // 候选的正对度必须比当前板好这么多才值得换
  // 追板时瞄准点的甩动速率上限（°/s）。原来硬编码 220：板本身只走 9°/s，
  // 220°/s 只会在过渡瞬间产生"急甩"（用户看到的抖动）。压到 80~120 更平顺。
  double chase_slew_dps = 120.0;   // 实测：220 与 120 成绩持平（54.3 vs 53.0），但 120 甩动速度减半更平顺；60 太慢会掉成绩
  // 振幅 h 的时间平滑系数（每帧）。h 是物理常量（环的角半径），本来就不该逐帧跳；
  // 实测逐帧 |Δh| p99 = 0.138°，乘进预测方位后等于 ~25°/s 的瞄准速率抖动
  // （板本身只走 8.5°/s）→ 这就是"云台不正常抖动"的主因。
  double ring_hw_fit_alpha = 0.02;
  // ---- 检测框中心的姿态偏差标定（真值实测，docs/07 §43）----
  // 真值对比发现：我们测到的板方位系统性偏高，而且偏差随"正对度"变化：
  //   face≈0.5 → −0.17°；face≈0.8 → +0.31°；face≈0.95 → +0.28°（跨度 ~0.5°）
  // 这类"随姿态漂移"的偏差会直接污染相位拟合，是瞄准误差重尾的来源之一。
  // 模型：bias(face) = offset + slope × face（度）；az_corrected = az − bias。
  bool det_bias_correct = false;      // 默认关闭，A/B 验证后再定
  double det_bias_slope = 0.99;
  double det_bias_offset = -0.662;
  bool use_el_harmonic = false;    // 是否用池化谐波预测俯仰（实测更差，默认关）
  double fire_obs_age_gate_ms = 200.0; // 观测太旧就不开火（原 aim.yaml 值；90 会把射速压到 7.8 发/s）
  std::string force_model = "auto";   // auto | cv | harm（消融用）
  double ring_el_offset_deg = 0.0;     // 预测残差门槛（像素）

  double lost_timeout_ms = 260.0;    // 超过这个时间没有观测 → 判定丢靶
  double hold_ms = 220.0;            // 丢靶后继续保持火控（短时预测）的时长

  // 运动模型参数
  double circle_omega_min = 0.3;     // rad/s，环模型角速度有效范围
  double circle_omega_max = 9.0;
  double radius_min = 0.08;          // m
  double radius_max = 0.45;
  double plate_width_small = 0.135;  // m，小板灯条外缘间距（PNP 用）
  double plate_height_small = 0.086;   // 实测标定（框高 42 px @2.67 m）
  double plate_width_large = 0.230;
  double plate_height_large = 0.086;
};

struct Config {
  CameraConfig camera;
  DetectorConfig detector;
  AimConfig aim;
  LightBarConfig lightbar;
  VizConfig viz;
  bool display = false;
  double latency_fixed_ms = 0.0;  // 额外固定延迟补偿（云台响应/发弹延时）


};

}  // namespace rmaim
