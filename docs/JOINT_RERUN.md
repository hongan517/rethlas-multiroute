# 联合调度与联合重跑

本文件说明当前联合调度器的入口、运行时分工、默认关闭的实跑边界和离线验收方法。实现位于 `rethlas_step5/joint_rerun.py`，命令行入口为 `scripts/run_joint_rerun.py`。

## 运行模式与分工

- **早期多路线 Explore**：单路探索与组级协调的离线工程演示；`multiroute explore` 明确禁用，不构成自动 GPT 审查闭环。
- **联合审查模式**：Step5 负责数学推导、技术重试和候选修复；GPT 只在配置启用时审稿，可打回并触发返修和复审。Step5 不能自批，任何模型输出都不会自动进入已证库。
- **`p0-three-incremental`**：固定三题白名单的增量模式，GPT 预算必须为 0，仅执行 Step5 增量推导，审查另行进行。该模式不能用于任意导入新题单。

协调器负责固定任务白名单、预算预留、共享 Step5 容量、未知请求对账、额度和发送前门禁。模型通过、GPT 审查通过或工程测试通过都不等于数学证明。

## 安装与离线验收

要求 Python 3.10+。在仓库根目录执行：

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -e . pytest
.venv\Scripts\python -c "import rethlas_step5.joint_rerun as j; print(j.__file__)"
.venv\Scripts\python -m pytest -q tests/test_joint_p0_three.py tests/test_joint_night_26_review.py tests/test_joint_night_recovery.py tests/test_joint_replay.py tests/test_multiroute_core.py tests/test_package_resilience.py
```

这些测试使用假传输、临时目录和脱敏回放数据，不调用真实模型、不读取真实额度、不启动旧驱动。回放 fixture 只保留可复现的元数据，不包含证明正文、原始回执或真实账本。

## 入口与默认关闭的实跑开关

`scripts/run_joint_rerun.py` 支持以下操作：

```text
preflight, diagnose-quota, dry-run, start, status, pause, resume,
stop, archive, adopt-release, reset-step5-circuit
```

配置、运行根和批次 ID 必须显式提供：

```powershell
.venv\Scripts\python scripts/run_joint_rerun.py preflight --config <config> --root <run-root> --batch-id <batch-id>
.venv\Scripts\python scripts/run_joint_rerun.py dry-run --config <config> --root <run-root> --batch-id <batch-id>
```

真实 `start`/`resume` 必须显式传入 `--live`，并通过与当前 checkout 绑定的 release receipt、配额、包装器和发送前检查。设置环境变量不会绕过授权；上传版不包含本机实跑授权，示例配置也未激活。

## 固定范围与预算

联合调度器只接受代码中定义的固定范围和白名单，不能通过配置任意新增题单。`night-26-review` 与 `p0-three-incremental` 还强制任务顺序；`five` 与 `pilot-v4-03` 校验集合、逐题预算和全局预算：

- `five`：历史五题联合范围。
- `extra-11`：仅 GPT 的额外范围，Step5 预算为 0。
- `night-26-review`：夜跑联合审查范围，包含首审与复审预算。
- `pilot-v4-03`：单题 pilot 范围。
- `p0-three-incremental`：三题增量范围，GPT 预算为 0，Step5 总预算和逐题预算固定。

模板中的日期、路径和摘要都是占位符，不能直接用于实跑。新批次必须重新确认绝对截止、预算、包装器摘要和本机授权记录。

## 预算、额度与发送前检查

批次状态是持久化预算账本。请求在预留时计费；恢复同一预留保留原 ID 和费用。发送许可没有可信终态回执时保持 `unknown`，不会自动重发。

GPT 发送前必须取得本次有效、未过期、未消费且身份绑定的配额样本。Step5 不查询、不清空也不消费 GPT 样本。联合模式在第一笔 GPT 数学请求前只读检查共享 Step5 容量池；`sending` 或 `unknown` 租约持续占位，直到可信终态回执完成对账。

暂停或停止只阻止新派发，不取消已经发送的请求。受控的本地占位释放只解除本地容量约束，不代表远端请求已取消。

## 审查、返修与恢复

联合模式区分本路前稿与跨路交接；盲审排除本路前稿。GPT 打回后，Step5 按返修目标修复并再次提交复审。技术重试保留逻辑任务 ID；截断重试必须缩小子目标或记录授权预算变化。

断点恢复沿用原 `run_id`，并检查身份、账本、未知请求和候选来源。`adopt-release` 只用于已暂停且空闲批次，保留历史 attempt 和预算；`reset-step5-circuit` 只处理已诊断的技术空流事件，不删除回执、租约或费用。

## 包装器与凭据

`external/step5_request.ps1` 与 `scripts/step5_request_offline.ps1` 共用 `scripts/step5_request_core.ps1`。生产包装器不包含默认服务地址或凭据路径；必须显式提供：

```powershell
$env:RETHLAS_STEP5_ENDPOINT = '<authorized-endpoint>'
$env:RETHLAS_STEP5_CREDENTIAL_PATH = '<credential-path>'
```

离线包装器只接受回环 HTTP 端点，凭据可选。生产包装器的显式端点覆盖还必须显式提供凭据路径；环境变量默认端点与显式端点使用相同的 scheme/回环校验，纯 HTTP 仅限回环测试接收器。任何包装器摘要和等价性都必须针对实际部署文件重新核验。

## 已知限制

- 断流可能导致 `unknown` 并持续占位；本地释放不代表远端取消。
- 模型通过不能直接进入已证库。
- 当前任务范围有白名单，尚不能任意导入新题单。
- 上传版没有本机实跑授权，不宣称生产验收或全域审计通过。
