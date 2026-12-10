> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 预应力离心管桩蒸压养护强度微批聚合与重排等价系统 (`pile_autoclave_str`)

本工程面向预应力高强混凝土离心管桩（PHC）蒸压养护产线，实现多蒸压釜、多养护架微批传感器采样与试块早期抗压强度回归建模引擎。系统基于 Python 3.11 纯标准库构建，确保单桩流式、微批切分、整釜全批、乱序到达与分釜分片五种执行模式下数值归约结果一致，并通过 SQLite WAL 提供养护曲线版本锁定、幂等提交与回滚隔离。

## 本地纯 Python 快速验证与 CLI 探测

项目零第三方依赖，可直接在 Python 3.11+ 环境中运行全量测试与诊断命令：

```bash
# 1. 运行标准库全量单元测试（无需安装任何依赖）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. 若本地已安装 pytest，亦可直接执行
PYTHONPATH=src pytest -q

# 3. 运行端到端蒸压釜养护强度聚合演示
PYTHONPATH=src python3 -m pile_autoclave_str.cli demo

# 4. 运行流式微批内存与吞吐基准测试
PYTHONPATH=src python3 -m pile_autoclave_str.cli bench --items 600 --batches 30

# 5. 运行并发乐观锁冲突、曲线回滚隔离与幂等重放演练
PYTHONPATH=src python3 -m pile_autoclave_str.cli fault-replay

# 6. 运行回滚补提压测（乱序补提与干净整釜比特一致，耗时/峰值内存增幅 ≤1.5 倍）
PYTHONPATH=src python3 -m pile_autoclave_str.cli rollback-stress

# 7. 启动本地标准库 HTTP 诊断与聚合接口服务（默认端口 18488）
PYTHONPATH=src python3 -m pile_autoclave_str.cli serve --host 127.0.0.1 --port 18488
```

## 核心子系统架构

系统按严格无环依赖图（DAG）划分为 8 个物理独立的业务子包，跨模块仅经由公开 `contracts` 与 `service` 契约衔接：

| 子包目录 | 核心职责 |
| --- | --- |
| `src/pile_autoclave_str/rack_intake` | 蒸压养护架传感器微批接入、空架掩码标注、养护窗口时间截断与规范键生成 |
| `src/pile_autoclave_str/yard_ckpt` | SQLite WAL 持久化（养护曲线版本、强度快照、提交日志、异常架位），乐观锁与回滚隔离 |
| `src/pile_autoclave_str/slurry_norm` | 水胶比/硅灰/离心转速平移不变归一化、仪表哨兵值剥离与零方差保护 |
| `src/pile_autoclave_str/kettle_merge` | 基于定点数整数累加与规范键指纹的多养护架分片归约器，保障五种执行模式数值一致 |
| `src/pile_autoclave_str/cure_weights` | 微批抗压强度残差梯度累积、聚合后全局梯度范数裁剪与步长衰减调度 |
| `src/pile_autoclave_str/steam_judge` | 蒸压饱和温压偏离检测、冷凝积水/欠养护离群架位降权与结构脱模安全闸门 |
| `src/pile_autoclave_str/mpa_reconcile` | 蒸压釜提交前后 MPa 对账、跨架位漂移遥测、异常釜拦截与全链路编排 |
| `src/pile_autoclave_str/pile_fuzz` | 五模式数值等价验证、并发回滚脏态重放与有界内存流式基准校验 |

## 领域模型与数值等价保障

每条养护架采样记录对应单根或单槽位离心管桩的成型与蒸压工艺参数：
- 工艺输入：`water_binder_ratio`（水胶比）、`silica_flour_pct`（硅灰掺量 %）、`centrifuge_rpm`（离心转速 rpm）、`steam_pressure_mpa`（釜内蒸压 MPa）、`soak_temp_c`（恒温养护温度 °C）、`soak_hours`（恒温时长 h）。
- 质量目标与标识：`early_strength_mpa`（蒸压出釜早期抗压强度 MPa）、`pile_mass_kg`（桩体质量 kg）、`autoclave_id`、`rack_slot`、`is_empty_rack`、`cure_ts`。
- 数值核心特性：空架补齐槽位强制零贡献；晚于截断窗口的未来样本不进入当次拟合；高偏置转速与桩重采用平移锚点去中心化消除相消误差；跨分片与乱序到达采用定点数精确整数归约，保证五种切批与重排方式产出比特一致的梯度与参数更新。

## 标准库 HTTP API 接口

服务基于 `http.server.ThreadingHTTPServer` 实现，监听端口 `18488`，提供以下 JSON 接口：

| 方法与路径 | 说明 |
| --- | --- |
| `GET /healthz` | 服务健康状态与当前激活养护曲线版本号 |
| `GET /routes` | 列出所有可用接口路径与说明 |
| `POST /api/pile/kettles` | 提交蒸压釜微批样本，执行筛选、对账、闸门校验与幂等版本更新 |
| `GET /api/pile/curves` | 查询 SQLite WAL 中全部养护曲线版本（含激活、历史与隔离状态） |
| `POST /api/pile/rollback` | 将激活养护曲线原子回滚至指定版本并隔离异常版本 |
| `GET /api/pile/reconcile` | 获取最近提交的蒸压釜 MPa 误差对账摘要与跨架位漂移遥测（不含废版告警） |
| `GET /api/pile/adjudications` | 查询旧号补提裁定证据（可按 `commit_key` 过滤） |

## 旧号补提裁定

曲线回滚后，原提交键（旧号）的重试由系统在写事务内裁定并留存证据：同一釜原数据（规范键指纹一致）且原绑定版本已被隔离时，允许按当前激活曲线补提（响应 `status=resubmitted`，附 `adjudication` 证据）；改过读数的重传返回 `409` 冲突；过期修订期望的提交不会留下暂挂记录；其余同指纹重试保持幂等重放，绝不返回废版早强。乱序分批补提与干净整釜提交的早强结果比特一致。

## 可选容器化部署

如需在容器环境中启动 HTTP 服务，可使用根目录单容器配置（兼容 Apple Silicon `arm64` 与 `x86_64`，无需联网安装第三方包）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18488/healthz
```
