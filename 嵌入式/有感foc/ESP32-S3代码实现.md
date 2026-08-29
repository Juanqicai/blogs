# ESP32-S3 代码实现

这份工程把编码器采样、机械量计算、串级控制和三相 PWM 输出拆成了几个边界明确的模块。应用层只负责创建电机、执行校准、设置目标，并以约 1 ms 的周期调用更新接口。

工程使用 ESP-IDF 5.4.4。以下内容记录当前代码的组织方式，不把临时诊断入口当成正式控制结构。

## 工程结构

```text
config/motors.h
    电机、编码器、控制器和调试入口的集中配置

main/main.cpp
    app_main、任务创建、校准顺序、1 ms 主循环和调试序列

main/open_loop_test.cpp
    绕过编码器与 PID 的限时低压开环试验

usr/mt6701/
    MT6701 的 SSI 读取、帧解析和连续性保护

usr/motor/
    电机生命周期、校准、角度累计、速度估算和串级控制

usr/foc/
    Ud/Uq 到三相占空比的变换，以及 MCPWM 资源管理
```

`Motor` 的 C++ 包装层拥有底层 C 句柄。构造阶段只复制配置，`init()` 才申请 GPIO、SPI 和 MCPWM 资源；析构阶段会停机并释放这些资源。未启用的配置项不会触碰硬件。

## 当前硬件配置

当前启用的是 `motor1`，第二台电机只保留模板。

| 项目 | 当前值 |
|---|---:|
| U、V、W 相 PWM | GPIO2、GPIO42、GPIO41 |
| 驱动使能 | GPIO1 |
| SSI DO、CLK、CSN | GPIO38、GPIO39、GPIO47 |
| SPI host | SPI2_HOST |
| SSI 时钟 | 1 MHz |
| 直流母线 | 12 V |
| PWM | 20 kHz，10 bit |
| 电机极对数 | 7 |
| 编码器角度比例 | 2.0 |
| 校准电压 | 3 V |
| 速度 PI | Kp 0.110，Ki 6.913 |
| 速度环电压上限 | 6 V |
| 位置 P | Kp 14.188 |
| 控制周期 | 1 ms |

`encoder_angle_scale = 2.0` 是这套机械安装和传感器输出的兼容参数，不是所有 MT6701 项目都应采用的固定值。普通一圈输出对应转子一圈时通常应为 1.0。

目前位置调试序列已启用，每 750 ms 依次发送以下目标：

```text
0, 90, 180, 270, 0, 180, 0, 270, 180, 90 deg
```

自动整定、周期角度遥测、跨零诊断打印和独立开环测试当前均为关闭状态。GPIO48 异常指示仍在闭环入口中工作。

## 启动顺序

正常入口的顺序如下：

1. 配置 GPIO48 异常指示器。
2. 检查 1 ms 周期能否由 FreeRTOS tick 表示。
3. 为每个 `configured=true` 的条目创建并初始化 `Motor`。
4. 串行校准所有已配置电机。
5. 所有校准完成后，再按照 `startup` 配置启动各电机。
6. 进入使用 `vTaskDelayUntil()` 调度的控制循环。

校准是阻塞操作。工程先完成全部校准，再启动任何一台电机，避免某台电机在运行时因另一台电机的校准延迟而失去固定更新节拍。

如果初始化或校准中途失败，已创建对象会按生命周期释放资源，驱动器也会保持或回到禁用状态。

## 1 ms 控制循环

控制循环依次处理应用目标和每台电机的 `update()`。更新接口内部完成一整条数据路径：

```text
读取 SSI
  -> 更新单圈角和累计位置
  -> 估算速度并滤波
  -> 位置 P 生成速度目标
  -> 加速度斜坡
  -> 速度 PI 生成 Vq
  -> 计算电角度
  -> 输出三相 PWM
```

控制器使用实际测得的采样间隔参与速度估算、积分和斜坡，而不是把每次调用都硬编码成精确 1 ms。`vTaskDelayUntil()` 仍然很重要，因为它能限制长期漂移和明显抖动。

速度或位置模式下，采样间隔超过配置中的 `max_sample_interval_ms` 会锁存故障并停止输出。这个保护避免控制器拿着长时间失真的速度估计继续给电机施加转矩。

主循环中不应加入串口打印、文件操作或长时间等待。低频业务逻辑可以按时间戳触发，但 `Motor::update()` 仍应继续按固定节拍执行。

## 电角度与控制输出

校准后，运行时电角度按下式得到：

```text
theta_e = wrap(
    sensor_direction
    * pole_pairs
    * encoder_angle_scale
    * encoder_angle
    - electrical_zero
)
```

位置模式先经过位置 P 和速度 PI，速度模式直接经过速度 PI，Vq 模式则直接使用给定的 q 轴电压。三种模式最后都进入同一个调制函数。

当前实现固定 `Ud = 0`，只给出 `Uq`。它没有相电流采样，也没有 Clarke/Park 电流反馈和 `Id/Iq` 电流闭环。因此代码更准确的描述是“有感角度下的电压型正弦换向”，而不是完整的电流闭环 FOC。

## MCPWM 初始化

每台电机占用一个 MCPWM group，内部使用一个 timer、三个 operator、三个 comparator 和三个 generator。

计数参数由下式得到：

```text
period_ticks = 2^resolution_bits - 1
timer_resolution = pwm_frequency * 2^resolution_bits
```

当前配置为 20 kHz 和 10 bit。计数器向上计数，周期开始时输出拉高，达到 compare 值时拉低。三个 comparator 在 TEZ 时统一更新，减少同一 PWM 周期内三相更新时间不一致的问题。

ESP-IDF 的 MCPWM prelude 驱动负责外设资源的创建和删除。初始化失败时，代码只回收本实例已经成功申请的对象，不重启系统，也不影响另一组 MCPWM。

官方接口说明见 [ESP-IDF MCPWM 文档](https://docs.espressif.com/projects/esp-idf/en/v5.0/esp32s3/api-reference/peripherals/mcpwm.html)。

## 从 Ud/Uq 到占空比

`foc_run()` 先执行逆 Park 变换：

```text
V_alpha = Ud * cos(theta_e) - Uq * sin(theta_e)
V_beta  = Ud * sin(theta_e) + Uq * cos(theta_e)
```

然后得到三相电压：

```text
Vu = V_alpha
Vv = -0.5 * V_alpha + sqrt(3)/2 * V_beta
Vw = -0.5 * V_alpha - sqrt(3)/2 * V_beta
```

代码用三相最大值和最小值计算公共偏置：

```text
Voffset = -(Vmax + Vmin) / 2
```

偏置加回三相后，再按母线电压归一化到 0 至 1 的占空比。这个公共模注入方式等价于常见的 SVPWM 连续调制形式，能够更充分地使用直流母线电压。

最终占空比还会被钳制到有效范围。速度 PI 的电压限制和 `Vdc / sqrt(3)` 的线性调制限制共同约束 `Vq`。

## 传感器与电机实例的对应关系

每个电机实例有独立的：

- MCPWM group；
- SPI host；
- 三相 PWM GPIO；
- 编码器 CLK、DO、CSN GPIO；
- 驱动使能 GPIO；
- 控制状态和校准结果。

ESP32-S3 只有两个 MCPWM group，因此当前结构最多启用两台电机。第二台的 GPIO 还是 `-1`，`configured` 也为 `false`，它只是配置模板。

配置校验会拒绝 GPIO 冲突、无效极对数、非法控制参数和重复的外设组。多台电机仍由同一个控制任务串行更新，不应在另一个任务同时修改某个电机实例。

## 日志任务与栈空间

早期遥测任务使用 2048 字节栈，在浮点日志格式化期间发生了 `mt6701_uart` 栈溢出。ESP-IDF 的 `xTaskCreate()` 栈深度参数按字节计算，修正后相关诊断任务统一预留 4096 字节。

遥测和跨零诊断均通过队列把快照交给低优先级任务。控制任务只做非阻塞发送，队列满时丢弃过期遥测，不等待 UART。这样可以避免串口 FIFO 和日志格式化直接阻塞 1 ms 控制路径。

ESP-IDF 对 FreeRTOS 差异的说明见 [ESP-IDF FreeRTOS 文档](https://docs.espressif.com/projects/esp-idf/en/v5.1/esp32s3/api-reference/system/freertos_idf.html)。

当前周期遥测和跨零诊断打印已关闭。需要重新启用时，仍应观察任务栈余量和控制循环最坏执行时间。

## GPIO48 异常指示

闭环入口把 GPIO48 用作编码器异常指示，不承担电机控制功能。

SSI 采样路径只设置一个原子标志。独立的 `esp_timer` 每 10 ms 检查该标志，发现异常后把 GPIO48 拉高约 500 ms。连续异常会延长高电平时间。

这种做法没有新增 SSI 读取，也不会在控制任务中延时。指示器表达的是“采样路径触发过异常回调”，不能单独证明故障来自传感器、供电、时钟或线路中的哪一项。

独立开环测试启用时，GPIO48 改为表示测试正在给电机通电，不再表示编码器异常。两种含义不会在同一个固件入口中同时出现。

## GPIO40 的边界

当前应用代码没有配置或驱动 GPIO40。电机 PWM 使用 GPIO2、GPIO42 和 GPIO41，SSI 时钟使用 GPIO39。

GPIO40 也是 ESP32-S3 默认 JTAG 信号 `MTDO` 可使用的管脚之一。调试接口、板级连线和应用 GPIO 复用应分开检查，但没有代码证据支持把 GPIO40 认定为本次现象的根因。

JTAG 管脚说明见 [ESP32-S3 JTAG 配置文档](https://docs.espressif.com/projects/esp-idf/en/v5.0.1/esp32s3/api-guides/jtag-debugging/configure-other-jtag.html)。

## 独立开环试验入口

`OPEN_LOOP_TEST_ENABLED` 是一次隔离诊断留下的入口，当前值为 0。启用后，固件完全绕过 SSI、校准、位置环和速度环，只对 `motor1` 输出限时的低压旋转磁场。

当前试验参数为：

```text
Vq       = 0.6 V
speed    = 0.5 rps
rotate   = 6000 ms
```

这个入口只适合空载、电源限流并有人监看的诊断。它不能验证编码器正确性，也不能保证转子跟上指定的同步速度。

## 修改配置的顺序

新增电机或更换硬件时，配置可按以下顺序处理：

1. 先核对相线、使能脚、SSI 引脚和公共地。
2. 填写母线电压、PWM 频率、极对数和编码器比例。
3. 保持较低校准电压并完成方向与零点校准。
4. 先验证 Vq 直控，再验证速度 PI。
5. 最后启用位置 P 和业务目标序列。
6. 调参期间保留电压、速度和加速度限幅。

修改源文件后可在已激活的 ESP-IDF 5.4.4 环境中执行：

```powershell
idf.py build
idf.py -p COMx flash monitor
```

工程若缓存了已经失效的 Python 解释器路径，应先重新选择正确的 ESP-IDF 环境并清理 CMake 配置缓存。更换 Python 路径不会修复电机控制问题，它只负责恢复构建工具链。

---

本篇对应的理论基础见 [FOC 理论](./FOC理论.md)，控制器细节见 [PID 串级控制](./PID串级控制.md)，编码器路径见 [MT6701 与 SSI](./MT6701与SSI.md)。
