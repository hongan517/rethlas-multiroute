# Hermes 联合调度器韧性整改

本文件对应联合调度器韧性整改与故障回放验收的工程交付，并在独立复审反例中补强。整改只在隔离工作树进行；旧批次、旧回执、原包装器和生产配置均只读。所有自动验收使用本机假传输或回环服务，外部模型调用数为 0。

## R07 补强边界

- GPT 发前必须取得本次有效、未过期、未消费且身份绑定的配额样本；空探测、解析失败和复用查询 ID 都不写 `sent`。Step5 不查询、不清空也不消费 GPT 样本。
- 预留时生成跨批次唯一 `dispatch_id`，发送前写 `dispatch.json`；回执、wire 恢复和归档绑定完整身份。同号跨批回执隔离并保持未决。
- 联合模式在第一笔 GPT 数学请求前只读检查共享 Step5 配额池。未知租约持续占位；同池异根歧义拒绝。新批次超旧截止必须有独立授权记录。
- 本路前稿与跨路交接分离；盲审排除前稿；技术重试保留逻辑任务 ID；截断后必须有子目标或授权预算变化。
- 缺口按 `(gap_id, gap_version, premise_version)` 统计不同受益题；交接区分预留、发送、返回、批准和撤销。文本变化只记 `unevaluated`，完全重复记 `no_new`，都不自动算进展。
- 生产适配器 `external/step5_request.ps1` 与离线适配器共用 `scripts/step5_request_core.ps1`。外置已安装旧包装器保持只读，其等价性仍为 `not_verified`。

## 判定与账本

- `Batch.dispatch_decision()` 是唯一无派发副作用的判定入口。`status()`、`reserve()`、`begin()`、`final_gate()` 和回放使用同一套资格、阻塞原因、下一检查时间和恢复动作。
- 预留、发送许可、可观测发送、已知终态、未知、技术失败、有效候选、交接和批准分别统计。`step5_charged` 与 `step5_send_leases` 只计已经原子取得发送许可的租约；`step5_reservations` 包含尚未发送的预留。
- 技术失败不增加或清空数学停滞。只有同题、同路线、同缺口、同一组有效输入下，最近两轮有效数学输出均无新增，才暂停该方向。
- `sending` 与 `unknown` 各占一席；同一租约只计一次。未知任务永不自动重发。冷启动或复位后并发为 1；已有合法有效候选且空流数小于 2 时最多为 2。
- 根目录 `.joint-capacity.lock` 串行化共享同一 Step5 配额池的兄弟协调器。暂停优先于额度等待；截止、人工暂停和通道熔断不会被登录、排队或重启延长。

## 未知与对账

发送前持久化 attempt、task、prompt/config 摘要、许可和租约。`final_gate()` 原子消费单次许可后才允许调用传输。许可落盘后失联但没有可信未发送证明，一律保留未知。

`reconcile()` 只接受身份匹配的本地可信终态回执。重复回执幂等；损坏、跨批次或身份冲突的回执留在原处，不覆盖，状态记录 quarantine 原因与回执哈希。未知记录包含最近对账时间、下次检查、缺失证据和当前实际可用命令。没有配置只读服务商状态查询时，不伪造查询能力。

## 传输与截止

配置项位于 `step5`：

- `max_tokens`：默认 32768。
- `first_data_timeout_seconds`：默认 90。
- `idle_timeout_seconds`：默认 90。
- `total_timeout_seconds`：默认 480。
- `cleanup_timeout_seconds`：默认 30。

所有层使用同一传输预算。最终发送点取绝对硬截止、GPT 提前停止线和本地清理余量的最早者。耗时使用单调时钟；绝对截止使用带时区的 UTC 时间。流式阶段、结束原因、用量、请求 ID、正文长度和推理字符数逐层保留；推理正文不写入报告。

## 配置与迁移

样例见 `examples/joint-rerun-config.template.json`。顶层 `max_workers` 控制本地执行池大小（默认 3，最低 1）；Step5 物理并发仍由通道健康和未知租约单独限制。新批次必须重新确认绝对截止、预算和包装器摘要；模板使用占位日期与固定白名单 ID，逐题预算受 scope 约束，不能任意替换或扩大。配置冲突会拒绝启动，不会静默换预算。

旧状态文件采用附加字段迁移：缺少新统计、交接、批准或对账字段时只补默认值，不推断历史成功，不删除旧 attempt、事件或回执。旧版进程不得直接接管包含未知租约或单次许可的新状态。回退时先停止调度器并保留状态，再在独立副本逆序 revert；不要用旧代码继续写新状态。

## 一键离线验收

```powershell
.venv\Scripts\python.exe scripts/run_resilience_acceptance.py --output artifacts/resilience
.venv\Scripts\python.exe scripts/run_resilience_acceptance.py --full --output artifacts/full
```

显式慢流回环集成（可能超过 150 秒）：

```powershell
.venv\Scripts\python.exe scripts/run_resilience_acceptance.py --transport-integration --output artifacts/slow-transport
```

每条命令生成可解析 JUnit XML、`report.json`、stdout/stderr 和退出码。只有真实退出码为 0 且无失败时才标 `offline_pass`；真实服务性能始终标 `not_verified`。
