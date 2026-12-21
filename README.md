# Rethlas Multi-route

基于 Rethlas Step5 单路 Explore 的同题多证明路线协调器，并包含联合调度、Step5 推导与技术重试、GPT 审查打回/返修/复审、断点恢复、额度与发送前检查，以及 `p0-three-incremental` 三题增量模式。当前交付只包含离线工程实现与验收；真实模型、真实 Worker、Codex、正式验证、终审和数学发布均默认关闭。

## 能力与边界

- 保留同一 `problem_id`，每条路线每次执行使用独立 `run_id`；原地恢复沿用原 ID，派生修复新建 ID 并记录父候选。
- 轻量组级协调器只写 `<work>/multiroute/<problem_id>/<group_id>/`，不反写单路 `runs/`、`memory/` 或正式证明目录。
- 首轮只读冻结快照；之后按路线检查点拉取已批准证据。慢路线不形成全局屏障。
- 每轮保存不可变候选，可多选互补局部结果，也可选回早期版本。选旧版不产生新请求。
- 组账本先原子预留请求，再通过适配器绑定单路 `Ledger`/`Step5Runner`。重试是新请求；来源链按请求 ID 并集计费。
- 同组连续两次空正文降到并发 1，第三次触发可恢复熔断。超时状态不明的名额保留到显式对账。
- 证据按固定版本引用；同模型认可不能变成可引用批准。撤销只影响实际依赖下游。
- 生产证据库要求显式审批密钥；批准事件使用 HMAC 签名，可信历史必须携带由实际历史文件核验后生成的签名清单。测试证据只能进入隔离测试库。
- 超时取消等待不会杀死物理 Worker；调度器持久化 physical-in-flight 租约，在 Worker 完成或操作者明确放弃前禁止新分派。
- `multiroute explore` 本轮始终拒绝，即使 `--allow-real true` 或环境变量残留也不建组、不预留额度。

## 当前运行模式

- **早期多路线 Explore**：单路探索与组级协调的离线工程演示；`multiroute explore` 明确禁用，不构成自动 GPT 审查闭环。
- **联合审查模式**：`scripts/run_joint_rerun.py` 协调 Step5 与 GPT。Step5 负责推导与技术重试；GPT 只在配置启用时审稿，可打回并触发返修和复审。Step5 不能自批，任何模型输出都不会自动进入已证库。
- **`p0-three-incremental`**：固定三题白名单的增量模式，GPT 预算必须为 0，仅执行 Step5 增量推导，审查另行进行；不能用来任意导入新题单。

真实运行默认关闭。`start`/`resume` 必须显式传入 `--live`，并通过与当前 checkout 绑定的 release receipt、配额、包装器和发送前检查；设置环境变量本身不会获授权。上传版不包含本机实跑授权。

## 安装

要求 Python 3.10+。Windows 示例：

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -e . pytest
```

Linux/macOS 使用对应的 `python`/`pip` 即可。运行时无第三方依赖；`pytest` 仅用于测试。

上游基线为 `frenzymath/Rethlas` commit `887cc46427636bbdd235160a112f9a30ae81d040`，许可证 Apache-2.0 见 `LICENSE`。本仓库保留所需 Windows 单路代码；WSL Worker、MCP 服务与验证服务不在本交付中修改或启动。需要完整上游时按上游 README 安装，并保持相同提交基线。

## 离线命令

### 建立组计划

```powershell
.venv\Scripts\hermes-rethlas multiroute plan --input examples/public_plan.json --work work
.venv\Scripts\hermes-rethlas multiroute inspect --root work/multiroute/public_telescoping/public_serial_demo
```

`plan` 只冻结身份、配置、初始快照和路线清单，不调用模型。配置字段见 `examples/public_plan.json`；`statement.sections` 必须恰好六节，`request_limit` 与 `concurrency` 必须为正整数。

### 公开小题双演示与 M01–M08

```powershell
.venv\Scripts\python scripts/run_multiroute_acceptance.py
```

报告写入 `offline_runs/multiroute_acceptance/`。演示使用隔离测试库和预设离线替身：纯探索时同模型认可仍被拒绝引用；批准后 B 可引用 L 的固定版本，撤销后该引用转为 `needs_review`。这些是工程测试，不是证明成功率提升的证据。

验收状态由实际 JUnit 结果、公开演示、旧安全套件、历史检查和运行时外部动作计数器共同派生。`passed_with_skip`/`passed_with_skips` 不会被提升为 `passed`；有跳过、历史校验不一致或缺失时，顶层状态为 `incomplete` 并返回退出码 2。外部动作计数器与网络/进程哨兵覆盖公开演示运行期，不接受硬编码零值。

带本地历史回放（历史目录只读，不进入 Git）：

```powershell
.venv\Scripts\python scripts/run_multiroute_acceptance.py --history-root C:/path/to/history
```

也可回放单个运行：

```powershell
.venv\Scripts\hermes-rethlas multiroute replay --history-root C:/path/to/history --problem-id paper_<problem-id> --run-id auto_<problem>_<timestamp> --output replay.json
```

回放输出只含元数据、哈希和计数，不含证明正文。历史成功请求未持久化物理 ID，因此报告明确使用 `run+ordinal` 代理 ID，不冒充真实请求 ID。

### 原安全回归

```powershell
.venv\Scripts\python scripts/run_windows_safe_tests.py
```

真实 Worker 测试按原策略排除或跳过；`RETHLAS_ALLOW_REAL_WORKER_TESTS` 必须保持未设置。干净交付不包含私有历史资料，依赖这些资料的旧测试会显式跳过，不会用合成数据冒充历史通过。

### E01–E10 端到端离线集成

```powershell
.venv\Scripts\python scripts/run_multiroute_integration.py --output work/integration-audit
```

该入口通过正式 `SingleRouteExploreAdapter`、`Step5Runner`、`Ledger`、协议校验、组存储、预算、证据和选版代码运行公开小题；仅最底层 `ScriptedTransport.request` 返回确定性的原始 Step5 响应。原 Explore 与多路线入口共同调用 `auto.build_explore_draft_contract` / `auto.execute_explore_draft`，候选会真实写出 `draft.json` 并登记 Ledger checkpoint。输出包含三路最终 messages、完整驳回/修订/回选链、空响应熔断、1/2/3 并发峰值、两次成果复用演示、去重/跨年期限证据、JUnit 和 E01–E10 验收表。

期限语义为“截止后禁止新建 run 和预算预留”，但截止前已预留的请求仍可完成对账，候选与证据审计仍可落盘；恢复不会刷新截止时间。条件证据必须携带逐项条件包，并保持 `proof_status=conditional`、`publication_scope=conditional_only`。

可选完整回归与只读历史检查：

```powershell
.venv\Scripts\python scripts/run_multiroute_integration.py --output work/integration-audit-full --full-suite --history-root C:/path/to/history
```

输出目录必须为新目录或空目录。关键离线用例通过但历史资料或旧严格验收仍不完整时，入口保留 `incomplete` 并返回退出码 2；不会把跳过、缺失历史或 CRLF mismatch 提升为通过。第三方无需私有历史即可复现公开案例；不传 `--history-root` 时 E08/E09 的历史部分明确记为 `blocked`。复用边界见 `docs/MULTIROUTE_INTEGRATION_REUSE.md`。

## 联合调度入口与运行时角色

`scripts/run_joint_rerun.py` 是联合调度器入口，支持 `preflight`、`dry-run`、`start`、`status`、`pause`、`resume`、`stop`、`archive`、`adopt-release` 和 `reset-step5-circuit`。配置、运行根和批次 ID 必须显式提供； dry-run 与 live 使用同一协调器，但 live 还要求 `--live` 和有效 release receipt。

- **Step5**：生成数学候选、执行技术重试和断点恢复；不能审查或批准自己的候选。
- **GPT**：在启用审查的模式中执行盲审、打回、返修和复审；`p0-three-incremental` 中 GPT 预算为 0。
- **协调器**：负责固定任务白名单、预算预留、共享 Step5 容量、未知请求对账、额度和发送前门禁。
- **包装器**：`external/step5_request.ps1` 与 `scripts/step5_request_offline.ps1` 共用 `scripts/step5_request_core.ps1`；生产包装器的端点和凭据必须由参数或环境变量显式提供，离线包装器凭据可选。

示例配置只用于说明字段，未激活且不能直接实跑。联合模式、白名单和预算语义见 `docs/JOINT_RERUN.md`。

## 最小离线验收

在仓库根目录使用本仓库的 Python 环境：

```powershell
.venv\Scripts\python -c "import rethlas_step5.joint_rerun as j; print(j.__file__)"
.venv\Scripts\python -m pytest -q tests/test_joint_p0_three.py tests/test_joint_night_26_review.py tests/test_joint_night_recovery.py tests/test_joint_replay.py tests/test_multiroute_core.py tests/test_package_resilience.py
```

这些测试使用假传输、临时目录和回放数据，不调用真实模型、不读取真实额度、不启动旧驱动。回放 fixture 只保留脱敏元数据，不包含证明正文或原始回执。

## 单路适配

`SingleRouteExploreAdapter` 接受已配置的 `Step5Runner`，或按 `run_id` 创建 runner 的工厂。调度器先预留组请求，再把同一 `group_request_id` 作为单路账本的 `call_id` 并写入检查点；适配器复用 `Step5Runner.ask` 的请求、JSON 校验、单路账本与失败记录能力。

```python
from rethlas_step5.multiroute_adapter import SingleRouteExploreAdapter

adapter = SingleRouteExploreAdapter(make_isolated_runner)
scheduler = MultirouteScheduler(store, {"A": adapter, "B": adapter_b, "C": adapter_c})
result = scheduler.run_round(1)
```

`make_isolated_runner(prompt)` 必须为每次新 `run_id` 创建独立 `Ledger`、运行目录和客户端；恢复同一 `run_id` 时返回同一 runner。适配器同时校验 `problem_id`、`group_id`、`route_id`、`run_id` 与账本检查点绑定，直接注入 runner 也不能绕过。本交付不提供真实传输客户端。离线测试用假客户端跑通上述完整适配路径。

后续若单独授权真实接入，外部路径必须显式配置，代码不包含开发机默认值：`RETHLAS_CODEX_BIN`、`RETHLAS_GENERATION_ROOT`、`RETHLAS_VERIFICATION_ROOT`、`RETHLAS_QUOTA_SCRIPT`。设置这些变量不会绕过本轮离线边界或审批。

## 检查点与恢复

当前支持的共享时点是**每路线一次请求返回之后**，不是流式 token 或运行中的提示词。`run_round` 保存候选后返回；下一轮才拉取新快照。暂停会停止新请求并接收在途结果；恢复前检查身份、账本、未知请求和候选来源。

恢复示例：

```python
scheduler.pause("operator")
# 在途请求落盘后退出
scheduler.resume()
scheduler.run_round(2, resume_routes={"A": original_run_id})
```

JSONL 尾行截断只会丢弃不完整的最后一行；已写候选文件但索引未更新时，校验内容哈希后补回索引。重复恢复不重复计数。符号链接、目录 junction、硬链接、空 ID、路径越界、身份/配置/快照/证据篡改均拒绝。

请求超时只取消等待，不保证终止物理 Worker。`physical_leases.json` 记录仍未确认结束的请求；`reconcile()` 只处理预算状态，不会释放物理租约。Worker 完成后租约自动释放；只有操作者明确调用 `abandon_physical()` 才可在未确认终止时放弃该租约，并承担剩余并发风险。

## 目录说明

- `rethlas_step5/multiroute.py`：身份、不可变存储、锁、索引与恢复。
- `rethlas_step5/multiroute_budget.py`：请求预留、来源链计费、公平首轮、空响应熔断。
- `rethlas_step5/multiroute_scheduler.py`：分轮调度、在途上限、暂停/恢复、逐路线快照。
- `rethlas_step5/multiroute_adapter.py`：单路 `Step5Runner` 适配与账本绑定。
- `rethlas_step5/multiroute_evidence.py`：证据导入、条件核对、版本引用、撤销与队列导出。
- `rethlas_step5/multiroute_auth.py`：审批事件 HMAC 与历史清单签名/验签。
- `rethlas_step5/multiroute_audit.py`：运行期外部动作计数器与网络/进程哨兵。
- `rethlas_step5/multiroute_history.py`：只读历史来源链与严格资格检查。
- `rethlas_step5/history_adapter.py`：独立历史索引只读回放与来源清单哈希核验。
- `rethlas_step5/multiroute_acceptance.py`：公开小题双演示。
- `rethlas_step5/multiroute_integration.py`：E01–E10 六节题包、阶段 prompt、假传输与只读历史预览。
- `rethlas_step5/joint_rerun.py`：联合调度、Step5/GPT 分工、审查返修、恢复、额度与发送前门禁。
- `rethlas_step5/joint_replay.py`：脱敏回放数据的只读重建与独立计数。
- `scripts/run_joint_rerun.py`：联合调度器命令行入口。
- `scripts/run_multiroute_integration.py`：带外部动作哨兵的 E01–E10 离线集成入口。
- `scripts/check_wsl_safe_fs.py`：跨平台 `safe_fs` 离线隔离检查。
- `docs/MULTIROUTE_DESIGN.md`：架构与不变量。
- `docs/MULTIROUTE_INTEGRATION_REUSE.md`：原 Explore 与多路线入口的函数复用对照。
- `docs/OFFLINE_ACCEPTANCE.md`：离线验收命令、判定边界与未执行项。
- `baseline/REPORT.md`：冻结基线及后续隔离修复记录。

## 回退

实施工作目录保留本地基线标签 `baseline-before-multiroute`；交付仓库只包含审查后的干净历史，不推送私有实施历史。回退当前交付提交可用：

```powershell
git revert HEAD
```

## 已知限制与未验证项

- 断流或进程失联可能使请求进入 `unknown` 并持续占位；受控的本地占位释放不代表远端请求已取消。
- 模型通过、GPT 审查通过或工程测试通过，都不能直接进入已证库或构成数学证明。
- 当前任务范围受固定白名单和预算约束，尚不能任意导入新题单。
- 上传版没有本机实跑授权，不宣称生产验收或全域审计通过。
- 真实并发、Step5 吞吐与证明质量、真实 Worker 双端联调，以及任何数学成果的独立审查与发布，均待后续单独授权。当前真实新请求、真实 Worker 启动、正式验证、终审和证明发布数均为 0。
