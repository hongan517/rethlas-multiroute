# 多路线 Explore 离线集成：复用边界

本表对应 `scripts/run_multiroute_integration.py` 与 `tests/test_multiroute_integration.py` 的实际调用路径。结论：本轮没有新增独立证明循环，也没有让 `DemoClient` 直接返回最终候选；唯一替换的是模型客户端最底层 `ScriptedTransport.request` 的原始响应。

| 层次 | 实际执行的函数 | 原先位置 | 本轮复用方式 | 允许的替身 |
|---|---|---|---|---|
| 组存储 | `GroupStore.create/add_route/save_candidate/select_reviewed_candidate/append_event` | `rethlas_step5/multiroute.py`，正式多路线实现 | 直接调用生产存储；候选、索引、事件、快照和选版均落盘；正式选版只接受候选及绑定审查 | 无 |
| 预算与并发 | `BudgetLedger.reserve/finish/reconcile`、`MultirouteScheduler.run_pipeline` | `multiroute_budget.py`、`multiroute_scheduler.py` | 每次生成、复核、修订先占组级名额；适配器固定 `max_attempts=1`，重试必须由新分派显式预留 | 可注入单调时钟和线程屏障 |
| 单路任务构造 | `validate_integration_task`、`build_integration_prompt`、`SingleRouteExploreAdapter.request` | `multiroute_integration.py` 负责六节题包；正式适配器负责身份、快照和请求绑定 | 正式适配器通过 `request_executor` 调用共享 `execute_explore_draft`；阶段 prompt 使用共享 `build_explore_draft_contract` | 仅替换底层传输 |
| 草案协议校验 | `auto.build_explore_draft_contract`、`auto.execute_explore_draft`、`auto.validate_auto_draft_response`、`Step5Runner.ask` | `auto.py`、`runner.py` | 原 `auto.run_auto` 与多路线适配器共同调用同一草案执行函数；候选实际写入 `draft.json` 并登记 Ledger checkpoint | 无 |
| 单路账本 | `Ledger.reserve_step5/complete_step5/fail_step5/set_checkpoint` | `ledger.py`，原 Explore 与多路线共用 | 每个路线独立 `ledger.json`，组请求 ID 绑定单路 call ID | 无 |
| 复核与修订 | `MultirouteScheduler.run_pipeline` 的 `stage=review/revise`、`build_integration_prompt` | 正式多路线调度器 | 复核只收到指定父候选、实际证明/声明和明确异议；修订收到同一父候选、异议和未闭合推断 | 模型响应由假传输提供 |
| 选版与回选 | `GroupStore.save_candidate`、`GroupStore.select_reviewed_candidate` | `multiroute.py` | v3 被驳回后按绑定审查回选 v2；审查 ID、规范哈希和路线必须匹配父候选；选版不调用模型，不新增预算 | 无 |
| 文件与记忆 | 组目录、`requests.jsonl`、`events.jsonl`、`candidates.jsonl`、`snapshots/`、单路 `ledger.json` | 正式存储实现 | 全部使用真实临时目录和检查点；崩溃恢复测试操作真实 JSONL 尾行与索引 | 无跨进程 Worker |
| 证据审查 | `EvidenceLibrary.submit/approve/reference/revoke`、`snapshot_for_route` | `multiroute_evidence.py`、`multiroute_auth.py` | 未批准内容不进入已审区；首/终审身份版本强制且不同；条件引用必须绑定版本化使用包；撤销使直接和间接引用待复核 | 仅隔离测试库可使用测试审批密钥；生产库拒绝测试证据 |
| 历史兼容 | `preview_history_v1_04`、旧 `run_multiroute_acceptance.py` | 新增只读预览；旧验收保持原入口 | V1_04 只做脱敏字段映射，不导入、不批准；旧历史验收期望值不改 | 无 |

## 原 Explore 入口与共同函数

- `auto.run_auto` 仍保留原行为：其内部 `make_draft` 调用共享 `execute_explore_draft`，随后可能进入 Worker、验证、终审或发布路径。本轮不运行这些外部路径。
- 原 Explore 与新入口共同使用的核心函数是 `build_explore_draft_contract`、`execute_explore_draft`、`Step5Runner.ask`、`Ledger` 的请求/检查点方法，以及 `auto.validate_auto_draft_response` 所代表的草案协议校验。共享函数统一处理 JSON 草案校验、chunked 协议解析/挽救、草案产物保存和检查点；Worker 蓝图写入与记忆更新仍留在原入口。
- 多路线原来的正式入口是 `SingleRouteExploreAdapter` + `MultirouteScheduler`。本轮没有为验收另写证明循环，而是让正式适配器的 `request_executor` 调用共享草案执行函数，再用假传输记录最终 messages。`finish_reason` 从 Ledger 已完成调用如实读取，不再硬编码为 `stop`。
- `multiroute_integration.py` 新增的职责仅限于：六节公开题包、阶段化 prompt、假传输、候选局部引理/求助的适配，以及 V1_04 只读预览。候选仍由正式适配器、Runner、Ledger 和调度器产生并保存。

## 复审后的契约与快照边界

- `EXPLORE_DRAFT_FIELDS` 是最终提示、严格校验和候选映射的唯一十字段定义；`response_kind` 由共享执行层补入，假回包不得伪造外层协议字段。候选 statement 从蓝图解析，保留 `S_n<=1/2` 等实际范围，不用原题 `S_n<1` 替换；集成解析在下一个二级标题处停止，旧批次蓝图的默认解析语义不变。
- 复核记录绑定父候选 ID、规范 SHA-256 和路线；`select_reviewed_candidate` 只接受这些绑定审查，并要求审查身份/版本和可完整审批候选。全部驳回时不选版，错父审查在预算预留前拒绝并记录为路线错误，不中止其他路线。
- 带缺口探索或 `current_conclusion=partial` 均保存为 `partial`，提取局部引理和失败强化命题，但 `complete_proof_eligible=False`，不能作为完整证明选版；正式完整证明审批规则未放宽。
- Help Request 在构建和投递两处都只接受已保存候选、保存缺口、路线允许材料与限制；投递时重新计算并逐字段比对，不能注入任意任务或未审证明。
- 证据匹配只读取候选生成时冻结的批准快照，按内容解析证据 ID，候选不得预置目标 ID。条件使用包必须存在于候选查询中并绑定证据版本、代入、依据、位置和未解除项；外部注入、直接 ID 和假值条件列表均拒绝。
- 归纳归档必须包含初值、含后继变量的完整递推，且两者都出现在候选证明中；只有占位文本或未写入证明的计算不能产生活动引用。
- pipeline 首轮使用启动时冻结快照；后续轮次在实际分派时刷新，因此新批准和撤销在下一轮可见。

## 期限语义

`deadline_utc` 是**新分派截止时间**，不是历史审计擦除时间：

- 新建 run 与 `BudgetLedger.reserve` 在截止时间或之后拒绝，且不写 run/request 记录；恢复既有 run 不刷新截止时间。
- 截止前已预留的请求仍可完成对账、保存候选和选版；在途结果不会因截止时间到达而被丢弃。
- 证据提交、审批、引用、撤销和快照属于本地审计操作，截止后仍允许，以便完整记录和撤销；它们不会产生新的模型请求。

跨年与截止后行为由 `test_injected_clock_crosses_year_and_resume_preserves_original_deadline` 和 `test_deadline_blocks_new_dispatch_but_allows_reconciliation_and_local_audit` 固定。

## 明确未执行

真实 Step5/GPT/Codex、WSL Worker、正式验证服务、终审、数学发布、`strict`、旧 `batch`、无模式 `auto` 和真实 `multiroute explore` 均未启用。`RETHLAS_ALLOW_REAL_WORKER_TESTS` 保持未设置。
