# 离线验收摘要

日期：2026-12-18。范围：多路线协调器工程实现；不启动真实数学实验、真实 Worker、正式验证、终审或证明发布。

## 结果

命令：

```powershell
.venv\Scripts\python scripts/run_multiroute_acceptance.py --history-root <只读历史目录>
```

结果：`status=incomplete`（退出码 2）。当前仓库已有 `offline_runs/multiroute_acceptance/acceptance_summary.json` 的真实状态如下；后续重跑一律以最新 summary 为准。

| 验收 | 状态 | 实测证据 |
| --- | --- | --- |
| M01 | passed | CLI 的 plan/inspect/replay/explore 分流与 fail-closed 测试；拒绝时不建组、不预留额度、不导入真实客户端 |
| M02 | passed | 同步屏障验证在途上限 1/2/3；同题两组目录、候选与客户端隔离 |
| M03 | passed_with_skip | 目录冲突、空 ID、路径越界、Junction、元数据篡改与符号链接替换测试；无权限创建符号链接的用例跳过 |
| M04 | passed | 完整 JSONL 尾行保留、孤儿候选对账、未知/跨组恢复预检、请求超时待核、部分组创建待核记录 |
| M05 | passed | 跨实例抢最后名额仅放行一次；持久暂停、显式熔断复位、截止时间、重试计费、来源链并集、选旧版零新增 |
| M06 | passed_with_skip | 纯探索/离线批准两次公开小题演示通过；验收脚本相关 pytest 含 1 个无权限符号链接用例跳过，因此不提升为 passed |
| M07 | passed | 证据来源类型不可变、条件递归合并、并发提交保留多来源、跨路线循环拒绝、版本不可变、撤销仅传播到实际依赖下游 |
| M08 | passed_with_skips | 原 Windows 安全回归通过；真实 Worker 测试排除，缺失私有历史用例显式跳过 |

`passed_with_skip`、`passed_with_skips`、`not_run`、`failed` 或历史校验不通过都不会提升为 `passed`；当前 summary 因 M03/M06/M08 含跳过且 `report_validation_current=false` 而保持 `incomplete`。

## 测试计数

- 多路线（当前 summary）：406 passed，4 skipped，0 failed，0 errors；`exit_code=0`。
- 原 Windows 安全套件（当前 summary）：发现 514 项，按安全策略排除 3 个真实 Worker 测试；运行 479 项，13 skipped，0 failed，0 errors；`exit_code=0`。
- 完整 `pytest tests/ -q`：877 passed、51 skipped、1432 subtests passed，0 failed；`exit_code=0`。
- 安全套件可在 pytest 之外独立运行；运行器强制注入合成外部路径并移除真实 Worker 开关，不依赖调用者环境。
- 独立 `history_adapter`：14 passed；真实 final16 索引 26 题回放与 222 个来源文件哈希核验通过。
- WSL `safe_fs` 离线检查：目录创建、路径越界、符号链接、安全追加、原子 JSON、独占目录共 6 项全部通过；未启动 Worker 或网络。复现命令：`python3 scripts/check_wsl_safe_fs.py --safe-fs /path/to/Rethlas/agents/generation/safe_fs.py --output offline_runs/wsl_safe_fs_acceptance.json`。
- WSL 协议回归在隔离 vendor 副本上运行：Worker 10 项、验证服务超时 3 项，全部通过；使用合成 `data/example.md` 和本地测试替身，未连接模型或验证服务，结束后无残留进程。
- `RETHLAS_ALLOW_REAL_WORKER_TESTS` 在进程中为未设置；验收脚本启动子进程前也会显式移除。
- Python 编译检查：`compileall` 通过。

## 公开小题

使用 `S_n=sum_{k=1}^n 1/(k(k+1))<1`，全程预设离线替身。

- 路线 A 保留 `L(k): 1/[k(k+1)]=1/k-1/(k+1)`；强化断言 `S_n<=1/2` 被 `n=2` 的 `2/3` 反例否定。
- 纯探索演示：L 只有同模型复核认可，B 引用被拒绝，已审清单为空。
- 离线批准演示：测试专用流程批准 L 的固定版本后，B 实际执行 `1/(n+1)-1/[(n+1)(n+2)] = 1/(n+2)`，并记录证据 ID。
- 撤销 L 后，B 的实际依赖引用状态为 `needs_review`。
- C 暂停/恢复后保持原 `run_id`，不阻塞 A、B。
- 求助请求只含局部命题，不含证明正文。

这些是机制演示，不是证明成功率或数学质量提升的证据。

## 历史回放

按来源链调用尝试去重（不是完整物理请求谱系）：

| 题目 | Step5 次数 |
| --- | ---: |
| V6_02 | 5 |
| V5_03 | 3 |
| V4_03 | 14 |
| V4_04 | 4 |
| V6_04 | 22 |
| 合计 | 48 |

GPT 消耗为 0。V4_03 选回第 2 轮新增 0 次；V6_04 继承 20、新增 2；五题原题解决数均为 0。V1_04 至 V6_01 严格资格扫描没有可导入的历史引理，真实共享区保持为空。

历史成功请求的物理 ID 未持久化，回放使用明确标注的 `run+ordinal` 代理 ID，因此 48 是调用尝试数，不能当作完整物理请求谱系。当前 summary 的 `evidence_gaps` 仍记录 `missing_source_run_id`、`failed_call_without_request_id` 和 `report_validation_not_current`。私有批次的 `REPORT_VALIDATION.json` 当前为 `mismatch`：期望 74447 字节，实际 75365 字节，SHA-256 也不一致，因此 `report_validation_current=false`，该验证记录不作为当前报告可信性的证据。

## 独立审查整改

独立只读审查曾给出 `verdict=fail`，其后完成以下修复并加入回归：跨实例预算竞争、完整 JSONL 尾行误删、暂停/熔断状态未持久化、跨组恢复、截止时间未拦截、非法响应遗留 in-flight、空响应熔断无法显式复位、部分组创建不可恢复。另修复验收脚本对坏历史计数/跳过测试仍报 passed、历史依赖递归资格、CLI 回放输出边界、证据来源类型与终审哈希绑定。后续复审发现的候选身份篡改、读取链接逃逸、多实例账本竞争、共享客户端绕过、直接超时租约遗漏、签名历史契约不匹配、撤销可回滚、条件/阶段/回放边界和验收旧快照等问题亦已加入回归。验收脚本现会在任何目录创建、演示清理或写入前，对 resolve 后的 output/history 双向拒绝相同及互相包含；回归覆盖历史位于 `output/pure_explore`、相同路径和 `..` 规范化别名，并核验受保护历史字节与文件数不变、无转义输出，合法隔离目录控制仍可生成 summary。整改后的当前验收仍为 `incomplete`：M03/M06/M08 含跳过，历史报告校验为 `mismatch`，因此不能宣称 M01–M08 全部通过；当前 summary 记录的真实外部动作计数仍为 0。

## 完整性与未执行项

- 当前 summary 记录回放前后 2738 个历史运行、引理与报告文件哈希一致。
- 与实施前私有清单比较，Windows 源 2371 个文件哈希全部一致；实施期间误写入源目录的适配器文件已迁入隔离副本，源 `README.md` 已按基线恢复并复核。
- WSL 8 个导入相关文件哈希一致，冻结 commit 仍为 `887cc46427636bbdd235160a112f9a30ae81d040`。
- 当前 summary 记录真实 Step5 新请求 0，真实 Worker 启动 0，正式验证 0，终审 0，新增证明发布 0；本次代码整改未执行任何真实外部动作。
- 真实并发、Step5 吞吐与证明质量、真实 Worker 双端联调、GPT 自动修订闭环均未执行，待后续授权。
