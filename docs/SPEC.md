# 接口与数据契约规范 (`pile_autoclave_str`)

## 1. 领域采样记录契约 (`PileRackSample`)

| 字段名 | 类型 | 单位 / 范围 | 说明 |
| --- | --- | --- | --- |
| `autoclave_id` | `str` | 非空字符串 | 蒸压釜编号，如 `AC-01` |
| `rack_slot` | `str` | 非空字符串 | 养护架层位编号，如 `R02-C04` |
| `water_binder_ratio` | `float` | `0.18 .. 0.60` | 混凝土浆料水胶比 |
| `silica_flour_pct` | `float` | `0.0 .. 50.0` | 磨细石英砂/硅灰掺量（%） |
| `centrifuge_rpm` | `float` | 有限实数 | 离心成型高速段转速读数（支持带高基准编码器偏置） |
| `steam_pressure_mpa` | `float` | `0.0 .. 2.5` | 蒸压釜恒压段表压（MPa） |
| `soak_temp_c` | `float` | `20.0 .. 240.0` | 恒温段实测釜温（°C） |
| `soak_hours` | `float` | `0.5 .. 24.0` | 恒温蒸压持续时长（h） |
| `early_strength_mpa` | `float` | `0.0 .. 140.0` | 出釜实测早期抗压强度（MPa） |
| `pile_mass_kg` | `float` | `>= 0.0` | 单根管桩成型质量（kg）；`<= 0` 自动视为空架 |
| `is_empty_rack` | `bool` | `true / false` | 空架补齐标记；为真时贡献严格为零 |
| `cure_ts` | `int` | Unix 秒时间戳 | 养护采样时间戳；大于 `cutoff_ts` 时被过滤 |

## 2. 规范特征顺序与哨兵值规则

模型输入特征固定为 6 维有序元组：
1. `water_binder_ratio`
2. `silica_flour_pct`
3. `centrifuge_rpm`
4. `steam_pressure_mpa`
5. `soak_temp_c`
6. `soak_hours`

故障仪表哨兵值规则（`GaugeSentinelRule`）：
- 读数等于 `-999.0`、`-99.0`、`9999.0`、`99999.0` 或非有限数（`NaN`/`Inf`），或传感器物理越界（如 `steam_pressure_mpa < 0` 或 `soak_temp_c < 0`）均判定为仪表哨兵。
- 哨兵读数在特征投影前替换为锁定曲线中心值（归一化后对应 `0.0`），并置 `has_sentinel=True` 交由 `steam_judge` 降权或隔离。

## 3. SQLite WAL 表结构规范

### 3.1 `autoclave_curves`
- `version INTEGER PRIMARY KEY`
- `curve_tag TEXT NOT NULL`
- `status TEXT NOT NULL CHECK(status IN ('active', 'superseded', 'quarantined'))`
- `feature_centers_json TEXT NOT NULL`
- `feature_scales_json TEXT NOT NULL`
- `weights_json TEXT NOT NULL`
- `bias_mpa REAL NOT NULL`
- `base_lr REAL NOT NULL`
- `step_index INTEGER NOT NULL`
- `revision_token TEXT NOT NULL`
- `parent_version INTEGER`
- `created_ts INTEGER NOT NULL`

### 3.2 `strength_snapshots`
- `snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT`
- `commit_key TEXT NOT NULL UNIQUE`
- `curve_version INTEGER NOT NULL`
- `kettle_id TEXT NOT NULL`
- `valid_pile_count INTEGER NOT NULL`
- `empty_rack_count INTEGER NOT NULL`
- `quarantined_count INTEGER NOT NULL`
- `mean_pred_mpa REAL NOT NULL`
- `mean_obs_mpa REAL NOT NULL`
- `rmse_mpa REAL NOT NULL`
- `max_abs_residual_mpa REAL NOT NULL`
- `parity_max_diff REAL NOT NULL`
- `batch_digest TEXT NOT NULL`
- `created_ts INTEGER NOT NULL`

### 3.3 `kettle_commit_log`
- `commit_key TEXT PRIMARY KEY`
- `curve_version INTEGER NOT NULL`
- `revision_token TEXT NOT NULL`
- `kettle_id TEXT NOT NULL`
- `batch_digest TEXT NOT NULL`
- `status TEXT NOT NULL`
- `payload_json TEXT NOT NULL`
- `committed_ts INTEGER NOT NULL`

### 3.4 `flagged_racks`
- `flag_id INTEGER PRIMARY KEY AUTOINCREMENT`
- `commit_key TEXT NOT NULL`
- `autoclave_id TEXT NOT NULL`
- `rack_slot TEXT NOT NULL`
- `cure_ts INTEGER NOT NULL`
- `reason_code TEXT NOT NULL`
- `severity REAL NOT NULL`
- `residual_mpa REAL NOT NULL`
- `applied_weight REAL NOT NULL`
- `quarantined INTEGER NOT NULL`
- `recorded_ts INTEGER NOT NULL`

## 4. HTTP JSON 契约

### `POST /api/pile/kettles`
请求体：
```json
{
  "commit_key": "KTL-20260501-01",
  "kettle_id": "AC-01",
  "cutoff_ts": 1760005000,
  "micro_batch_size": 8,
  "records": [ { "...PileRackSample..." } ]
}
```
响应字段包含 `status`（`committed` / `idempotent_replay` / `held`）、`curve_version`、`revision_token`、`valid_pile_count`、`empty_rack_count`、`quarantined_count`、`rmse_mpa`、`parity_max_diff`、`flags`。

### `POST /api/pile/rollback`
请求体：`{"target_version": 1, "reason": "condensation_drift"}`
响应字段包含 `rolled_back_to`、`quarantined_versions`、`active_revision_token`。

## 5. CLI 命令契约

| 子命令 | 参数 | 返回码 |
| --- | --- | --- |
| `demo` | `--db-path`（可选，默认内存库） | `0` 成功输出 JSON 摘要 |
| `bench` | `--items N`（默认 600） `--batches B`（默认 30） | `0` 输出吞吐与 `tracemalloc` 峰值 |
| `fault-replay` | `--db-path`（可选，默认临时目录） | `0` 验证并发锁、回滚隔离与幂等重放全部通过 |
| `serve` | `--host`（默认 `127.0.0.1`） `--port`（默认 `18488`） `--db-path` | 常驻监听直至中断信号 |
