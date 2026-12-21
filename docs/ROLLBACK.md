# 迁移与回退

## 新批次迁移

1. 使用 `examples/joint-rerun-config.template.json` 复制一份新配置，重新填写批次 ID、绝对硬截止、GPT 提前停止线、Step5 物理预算和包装器摘要。逐题预算由固定白名单与 scope 决定，不能任意修改。
2. 模板中的日期和授权字段均为占位符，不能直接用于实跑。配置冲突、顶层预算为布尔值、并发低于 1 或 GPT 最大在途不为 1 时拒绝启动。
3. 超过旧绝对截止的新批次必须提供 `batch_authorization` 指向的 `rethlas-batch-authorization-v1` 本地记录，绑定批次、用户确认、配置摘要、绝对截止、GPT 停止线、预算和包装器摘要；旧批次仍受原最早上限约束。
4. 联合模式先做只读容量池检查。`step5.capacity_roots` 默认为运行根及其 `runs/` 子目录；同池多根必须用 `step5.capacity_pool_root` 固定唯一规范根。未知租约占满时首笔 GPT 数学请求停止。
5. 旧状态文件由 `_ensure_state()` 附加迁移：只补缺失的新统计、交接、批准和对账字段，不删除旧 attempt、事件或回执，不把缺失字段推断为成功。
6. 含有 `sending`、`unknown` 或未决发送租约的旧批次只做只读副本模拟。新批次使用新的批次 ID 和运行目录，不得借迁移重发旧任务。

## 回退原则

- 先停止调度器并保留状态、回执和诊断文件，再在独立副本回退。
- 不要用旧版进程直接接管包含单次发送许可或未决租约的新状态。
- 回退只改变代码，不退款、不清空数学成果、不解除人工暂停、不释放未知容量。

## 独立副本逆序回退

以下命令应在交付仓库的独立克隆中执行，并先确认提交列表：

```bash
git log --oneline --decorate -8
git status --short
```

确认没有未提交修改后，按交付报告中的提交顺序逆序 `git revert --no-edit <sha>`。每步运行对应聚焦测试，并保留新旧账本与 JUnit XML。若回退提交产生冲突，停下检查冲突文件；不要用旧状态覆盖新状态。

回退后重新运行：

```powershell
.venv\Scripts\python.exe -m pytest tests/test_joint_replay.py tests/test_joint_resilience.py -q -ra
```

该命令用于确认只读回放和状态兼容边界仍可解释；它不授权恢复旧批次或发送真实数学请求。
