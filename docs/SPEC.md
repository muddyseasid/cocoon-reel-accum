# 接口与契约规格说明书 (`SPEC.md`)

## 1. 数据契约

### 1.1 采样输入 (`ReelSample`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sample_id` | `str` | 采样全局唯一标识 |
| `basin_id` | `str` | 煮茧槽编号（如 `basin-01`） |
| `position_id` | `str` | 缫丝车位编号（如 `pos-04`） |
| `event_ts_ms` | `int` | 传感器事件时间戳（毫秒） |
| `sample_seq` | `int` | 同时间戳下的单调序号 |
| `tension_cn` | `float \| None` | 解舒张力读数（厘牛，允许大基准偏置或哨兵值） |
| `sericin_ratio` | `float \| None` | 丝胶溶失率（允许哨兵值） |
| `denier_error` | `float \| None` | 目标纤度偏差监督残差（丹尼尔） |
| `slub_score` | `float` | 颣节/断丝原始脉冲置信分 |
| `filament_broken` | `bool` | 是否处于断绪状态（默认 `False`） |
| `is_padding` | `bool` | 是否为空槽填充位（默认 `False`） |

### 1.2 规则代际配置 (`EpochSpec`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `epoch_version` | `int` | 单调递增规则代际号 |
| `revision` | `int` | 乐观锁修订号 |
| `watermark_ts_ms` | `int` | 因果时间窗上限水位 |
| `learning_rate` | `float` | 纤度微批步进学习率 |
| `weight_decay` | `float` | L2 衰减系数 |
| `grad_clip_norm` | `float` | 梯度 L2 范数裁剪阈值 |
| `slub_threshold` | `float` | 颣节离群隔离阈值 |
| `temp_scale` | `float` | 置信分归一温度系数 |
| `sentinel_floor` | `float` | 缺失哨兵下界（默认 `-9000.0`） |
| `shadow_epoch_version` | `int \| None` | 二期预留影子灰度代际号 |

### 1.3 绪位治理策略 (`SlubGuardPolicy`)
除逐样本离群阈值外，新增跨批累计的车位级裁定参数（均由 `EpochSpec.slub_threshold`/`temp_scale` 派生并结合默认值）：

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `position_governance_enabled` | `True` | 是否启用累计证据车位治理 |
| `position_min_samples` | `6` | 最低有效样本数门槛，防止抖动过早定罪 |
| `position_min_outliers` | `2` | 最低异常样本数门槛 |
| `position_watch_ratio` | `0.20` | 进入 watch 的累计异常率 |
| `position_degrade_ratio` | `0.35` | 进入分级抑制（degraded）的累计异常率 |
| `position_quarantine_ratio` | `0.60` | 整位隔离（quarantined）的累计异常率 |
| `position_watch_factor` | `0.85` | watch 态保留的权重系数 |
| `position_soft_floor` | `0.05` | degraded 态在隔离阈值处的最小保留系数 |

`quarantine_whole_position` 仍保留为显式旧式兼容开关（按当前批次比例二元隔离），**默认不参与**主流水线；主流水线一律使用累计证据裁定。

## 2. 数值不变量要求

1. **五态提交等价性**：同一有效样本集分别按逐条（batch=1）、微批（batch=4）、合批（全量）、随机乱序以及按车位分片提交，最终归约均值、方差、加权梯度向量与步进权重的最大绝对差值均必须 `< 1e-12`。
2. **掩码与哨兵零贡献**：向任意有效批次中插入任意数量的空槽填充位（`is_padding=True`）、断绪样本（`filament_broken=True`）或哨兵样本（`None`、`NaN`、`-9999.0`），有效统计量与归约梯度必须完全不变（差值 `== 0.0` 或 `< 1e-12`）。
3. **大基准偏置精度保持**：对张力读数施加 `1e6` 至 `1e8` 级恒定基准偏置，标准化结果与无偏置参考值的误差必须 `< 1e-10`。
4. **因果水位封闭性**：`event_ts_ms > watermark_ts_ms` 的样本不得进入归一化统计或梯度累加，必须计入未来隔离列表。
5. **幂等提交与精确撤回**：重复提交相同 `(epoch_version, commit_key)` 返回幂等命中结果且不重复累加；对已提交分片执行撤回后，剩余累加和必须与从未提交该分片的参考结果一致（差值 `< 1e-12`）；重复撤回同一分片必须被幂等拦截。
6. **线性流式内存**：流式持续处理 `N` 条采样时，归约状态仅保留有界窗口摘要，峰值增量内存随窗口大小保持有界，不随历史总批次数呈平方增长。
7. **绪位裁定与拆分无关**：车位级裁定仅由跨批累计证据 `PositionEvidence`（有效数、slub 异常数、张力异常数、隔离数、断绪/缺失掩码数）决定；逐条、微批、整批、乱序、按车位分片提交必须得到相同的 `PositionVerdict` 与相同纤度权重（`< 1e-12`）。
8. **分级抑制与留据**：`degraded`/`quarantined` 车位按 `suppression_factor` 缩放其精确分位总计，持续异常绪位不得以满额权重扭曲全盆；`watch` 态与 `position_min_samples`/`position_min_outliers` 门槛保护偶发抖动不被误杀。每个 `PositionVerdict` 均携带 `evidence` 与 `thresholds`，可在 `GET /ledger`、`POST /ingest` 与 `reconcile` 响应中追溯。
9. **稳态续跑复现**：零波动稳态下，不间断处理与“关闭后重开账本继续处理”必须得到逐位相同的权重与裁定；`reconcile` 差值 `== 0.0`。

## 3. CLI 契约

- `python3 -m cocoon_reel_accum.cli demo [--seed 42] [--db :memory:]`
  输出结构化 JSON，包含 `active_epoch`、`five_mode_max_delta`、`isolated_future_count`、`isolated_slub_count`、`retracted_shards`、`checkpoint_digest` 与 `weights`。
- `python3 -m cocoon_reel_accum.cli bench [--items 600] [--batches 12]`
  输出吞吐（`samples_per_sec`）、`p95_latency_ms`、`peak_mem_kib` 与 `memory_ratio_2x_vs_1x`。
- `python3 -m cocoon_reel_accum.cli fault-replay [--seed 7]`
  执行五态等价校验、大偏置+填充隔离校验、代际并发乐观锁冲突校验、回滚陈旧隔离校验与迟到车位撤回对账，返回 `all_passed: true` 及各场景明细。
- `python3 -m cocoon_reel_accum.cli governance [--seed 11] [--count 48]`
  执行绪位治理对抗校验：逐条/微批/整批/乱序/按车位分片裁定与权重一致性、持续异常车位分级抑制、抖动车位免误杀、极端 slub 与整盆断丝判定、稳态续跑复现与 2 倍负载耗时比，返回 `all_passed: true` 及逐模式明细。
- `python3 -m cocoon_reel_accum.cli serve [--host 0.0.0.0] [--port 8000] [--db /tmp/cocoon_reel_ledger.db]`
  启动多线程 HTTP 服务。

## 4. HTTP 契约

所有 JSON 响应均返回 `Content-Type: application/json; charset=utf-8`。

- `GET /healthz` -> `200 OK`: `{"status": "ok", "active_epoch": 1, "revision": 1, "db_mode": "wal"}`
- `GET /routes` -> `200 OK`: `{"routes": [...]}`
- `POST /api/v1/reeling/ingest` -> `200 OK` / `400 Bad Request` / `409 Conflict`
  请求体包含 `commit_key`、`epoch_version`（可选，默认当前生效代际）、`samples` 列表；返回批次归约摘要、隔离统计、更新后权重、`governed_clean_count`、`position_verdicts`（含证据与阈值）及幂等标识 `deduplicated`。
- `GET /api/v1/reeling/ledger` -> `200 OK`: 返回当前生效 `EpochSpec`、累计已提交分片数、已撤回分片数、当前权重向量、`live_accumulator`、`governed_accumulator` 与 `position_verdicts`。
- `GET /api/v1/reeling/reconcile?epoch_version=<int>` -> `200 OK`: 对比实时累加器、治理后累加器与 SQLite 事件账本重放结果，返回 `reconciled: true` 与 `max_abs_delta`，并回显 `position_verdicts`。
- `POST /api/v1/reeling/epoch-rollback` -> `200 OK` / `400 Bad Request` / `409 Conflict`
  支持 `action="rollback"`（回滚至指定 `target_epoch` 并校验 `expected_revision`）或 `action="retract"`（撤回指定 `commit_key` 的迟到故障分片）。
- 未知路径 -> `404 Not Found`: `{"error": "not_found", "path": "..."}`。
