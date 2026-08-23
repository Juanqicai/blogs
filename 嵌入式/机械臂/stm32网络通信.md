# STM32 网络通信（LwIP）

机械臂需要和上位机/另一块板通信（下发目标关节角、回传状态、主从联动）。STM32F407 自带 ETH 以太网外设。有实现网络通信的硬件基础。

## 1. LwIP 原理

### 1.1 通信分层：一个"包"是怎么走的

网络通信从底到顶大致分四层。以 STM32 为例：

| 层 | 干了啥 | 我们的对应 |
|---|---|---|
| **应用层** | 业务逻辑，比如"发关节角" | `App/Net`（TCP/UDP 应用） |
| **传输层** | 端口到端口：TCP/UDP | LwIP 的 `tcp.c` / `udp.c` |
| **网络层** | IP 寻址、路由 | LwIP 的 `ip4.c` |
| **链路层** | 网卡帧、MAC、PHY | `ethernetif.c` + HAL ETH + LAN8720 |

数据从上往下逐层打包（每层加个头），到最底层变成一串以太网帧发出去；收到时反向逐层拆包。这就是"封装/解封装"。

### 1.2 TCP UDP

TCP比较负责，会要求不断检查数据，必须确认数据发送到，并处理各种情况，资源开销比较大。

UDP比较懒，发了就不管了，快，方便。


### 1.3 LwIP 是什么

**LwIP = Lightweight IP**，是专为嵌入式做的轻量级 TCP/IP 协议栈。

- 特点：内存占用小、CPU 要求低，可以不跑操作系统。
- 两种运行模式：
  1. 裸机：协议栈没有自己的线程，主循环里轮询调用 `MX_LWIP_Process()`。简单、无锁、资源少。
  2. 带 RTOS ：协议栈有独立线程，通过信号量/邮箱和线程通信。更复杂，一般配 FreeRTOS。

- 三种 API：
  1. Raw/Callback API（底层）：注册回调函数，协议栈收到包就调用。
  2. Netconn API（中层）：类似 socket，稍微高层。
  3. Socket API（高层）：和 PC 端几乎一样。

---

## 2. CubeMX 配置方法

配置分两步：先配 ETH（硬件/PHY），再配 LwIP（软件栈）。

### 2.1 配 ETH（Connectivity → ETH）

1. 模式：选 `RMII`。一般选择这个就可以
   - 对应 CubeMX 里的 `Media Interface = RMII`。
2. 引脚：RMII 需要这些引脚，CubeMX 选对模式后会自动分配：
   - `PA1` → `ETH_REF_CLK`（参考时钟 50 MHz）
   - `PA2` → `ETH_MDIO`，`PC1` → `ETH_MDC`（管理接口）
   - `PA7` → `ETH_CRS_DV`，`PC4` → `ETH_RXD0`，`PC5` → `ETH_RXD1`
   - `PG11` → `ETH_TX_EN`，`PG13` → `ETH_TXD0`，`PG14` → `ETH_TXD1`
3. PHY 地址：LAN8720 的地址是 0 。CubeMX 里选 PHY 库为 `LAN8742`。
4. 复位引脚：LAN8720 硬件复位`PE2`，低有效脉冲。

### 2.2 配 LwIP（Middleware → LWIP）

1. 打开 `LwIP` 中间件。
2. 版本：默认 `v2.1.2_Cube`。
3. IP 地址：默认静态 `192.168.1.240` / 掩码 `255.255.255.0` / 网关 `192.168.1.1`，DHCP 关（`LWIP_DHCP=0`）。
4. PHY：选 `LAN8742`。
5. 生成代码：CubeMX 会生成 `LwIP/App/lwip.c`（`MX_LWIP_Init/Process`）、`LwIP/Target/lwipopts.h`、`LwIP/Target/ethernetif.c`。
