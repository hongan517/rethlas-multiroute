# 多路线协调器设计（实施基线）

## 范围与硬边界

本设计实现 V2 的同题多路线离线工程协调器。`plan`、`replay`、`inspect` 不调用模型、Worker、Codex、验证服务、终审或数学发布。`explore` 仅为显式保留入口：本轮任何情况下拒绝执行，不预留额度。不借用 `batch`，不调用 `strict`，不使用无模式 `auto`。

单路产物保持不可变。协调器只写 `<work>/multiroute/<problem_id>/<group_id>/`；不反写 `runs/`、`memory/` 或正式证明目录。Windows 与 WSL 不共写数据库。

## 标识与冻结输入

- `problem_id`：六节题面、允许引用、禁用项的规范 JSON 及其 SHA-256。
- `group_id`：协调配置、初始可引用快照、请求总额、截止时间的规范 JSON 及其 SHA-256。
- `route_id`：组内唯一；方法、第一关键估计、失败判据、材料清单和首轮停止点。
- `run_id`：安全 ID；新建时 UUID，原地恢复沿用，派生修复新建并记录 `parent_candidate`。

首次推导的上下文只含初始快照。检查点之后才拉取增量；慢路线不形成屏障。

## 模块与接口

| 模块 | 职责 |
| --- | --- |
| `multiroute.py` | 规范校验、身份与配置、不可变版本、链接防护、部分创建待核记录、索引恢复 |
| `multiroute_budget.py` | 跨实例文件锁、原子请求预留、完成/待核、来源链并集、公平首轮、持久暂停与空响应熔断 |
| `multiroute_scheduler.py` | 检查点分轮、在途上限、暂停/恢复、请求超时待核、物理在途租约、非法响应技术失败、隔离替身客户端 |
| `multiroute_adapter.py` | 按 `run_id` 隔离并复用单路 `Ledger`/`Step5Runner`，组请求 ID 与单路 call_id 强制同值，直接注入 runner 同样校验绑定 |
| `multiroute_evidence.py` | 候选、条件证据、来源类型绑定、HMAC 批准、终审哈希绑定、固定版本引用、撤销传播、队列导出 |
| `multiroute_auth.py` | 规范 JSON 的 HMAC-SHA256 签名与验签，密钥只驻留内存 |
| `multiroute_history.py` | 五题来源链回放、历史引理递归严格资格检查、物理谱系缺口、签名历史清单 |
| `history_adapter.py` | 独立只读历史索引回放、schema/路径/统计校验、逐题来源清单与顶层清单交叉核验 |
| `multiroute_acceptance.py` | 公开小题双演示与安全不变量派生状态 |
| `multiroute_audit.py` | 外部动作计数器、网络/进程/模型/Worker/验证/发布哨兵 |
| `multiroute_cli.py` | 独立命令分流与 fail-closed 开关 |

组文件：`group.json`、`routes.jsonl`、`runs.jsonl`、`requests.jsonl`、`events.jsonl`、`candidates.jsonl`、`selections.json`、`snapshots/<hash>.json`、`review_queue.json`、`budget_state.json`、`physical_leases.json`、`index.json`；部分创建失败时保留 `creation_failure.json`，证据正文位于 `evidence/`。索引可由 JSONL 与不可变文件重建；不确定请求保持 `pending_reconciliation`，不能重置。

## 调度与预算

同一调度器支持在途上限 1、2、3。每次物理请求有稳定 ID，先在组账本原子预留，再以同一 ID 绑定单路 `Ledger` 的 `call_id`；生成、复核、修复、重试均占名额，选旧版不占名额。每条路线至少预留一次公平机会。重试是新请求；超时名额先保留并转入 `pending_reconciliation`，阻止新请求直到显式对账。跨实例预算操作使用同一个文件锁，暂停与空响应熔断状态持久化。

`Future.cancel()` 不能终止已经开始的物理 Worker。等待超时后，调度器把仍未确认结束的请求写入 `physical_leases.json`；该租约与预算检查、预留共用文件锁，跨调度器实例持续阻止新分派。Worker 正常完成时自动释放；`abandon_physical()` 是操作者明确承担风险的放弃动作，不代表请求已终止。

同组连续两次空正文后降到并发 1；继续失败则停在可恢复状态。技术失败与数学停滞分别计数。

## 证据规则

只有实际证明的 `verdict=correct`、关键错误/缺口字段存在且为空、独立终审 `approved=true`、`issues=[]`、证明与命题哈希同时匹配且满足原有门槛，才进入可引用快照。同模型复核、`nc_*`、汇总标签、测试回执均不合格。测试证据只能在隔离测试库中通过专用流程注入，生产入口拒绝；证据类型与可信历史标记属于不可变身份，批准时不得改写。

生产 `EvidenceLibrary` 必须获得至少 32 字节的显式审批密钥和独立终审身份白名单。批准事件携带 HMAC 签名，加载时重新验签并重放全部批准语义；缺失签名、篡改字段、同模型补票或与签名清单不一致均失败关闭。可信历史还必须携带由真实历史文件严格资格检查后生成的签名清单，按命题/证明哈希绑定到具体记录，不能由调用方自述 `actual`/`final`/`source`。密钥不写入账本。

条件结论按 `(P ∧ H) ⇒ Q` 保存并传递 H。引用绑定版本，记录使用位置。撤销只标记实际依赖下游；新版本不改写旧版本。求助默认关闭，启用后只分发局部问题，不直接分发未审证明。

## 检查点与恢复

检查点保存候选后返回协调器，不修改运行中的提示词。暂停停止新请求，接收在途结果并落盘。恢复先完整预检所有 `run_id` 的题、组、路线身份，再创建任何新映射；空 ID、未知 run、冲突目录、跨组接管、无来源候选一律拒绝。部分组创建失败保留 `creation_failure.json` 并处于 `pending_reconciliation`，不得自动清理或重建。

## 离线验收与未决基线

M01–M08 用隔离目录、同步屏障和可控替身。历史回放缺原件时列缺失，不补造。干净白名单副本缺失的私有历史用例显式跳过，合成安全回归全部保留。验收门从实际 JUnit/legacy 结果、演示安全不变量、历史哈希与运行期外部动作计数器派生；`passed_with_skip`/`passed_with_skips` 不提升为 `passed`，缺项或历史校验不一致时顶层为 `incomplete`。真实并发、吞吐、证明质量、GPT 自动修订闭环均待后续授权。最终计数与证据见 `docs/OFFLINE_ACCEPTANCE.md`。
