# 基线冻结报告（baseline-before-multiroute）

日期：2026-12-18
范围：仅工程基线；不启动真实模型、Worker、验证服务、审查或发布。

## 来源

- Windows 源目录不是 Git 仓库。按白名单导入 72 个 Python 文件（`rethlas_step5/`、`tests/`、`scripts/`），未导入题包、论文、证明、运行数据库或日志。
- WSL 上游为 `frenzymath/Rethlas`，冻结 commit `887cc46427636bbdd235160a112f9a30ae81d040`。
- WSL 工作树有 2 个已修改文件和未跟踪的 `agents/generation/step5/`、`agents/generation/safe_fs.py`、`agents/verification/tests/` 等。完整路径、哈希和未提交清单保存在本地私有清单，不进入 Git。
- 上游 Apache-2.0 许可证保留在 `LICENSE`；导入文件哈希见 `baseline/manifest.json`。

## 基线测试

命令：

```bash
python scripts/run_windows_safe_tests.py
```

隔离工作副本结果：

- 发现 487 项，运行 452 项，435 通过，5 失败，12 错误。
- 按现有安全策略排除 3 个真实 Worker 测试；`RETHLAS_ALLOW_REAL_WORKER_TESTS` 保持未设置。
- 17 个失败/错误项均依赖未导入的私有历史证据，或依赖历史索引中的原机绝对路径；没有真实请求或 Worker 被启动。

另在包含历史产物的临时副本中运行同一命令：484 项运行，461 通过，23 错误。错误集中在历史索引仍指向原机路径，以及 V5_03 已存在两个历史运行而旧测试只预期一个。该结果说明“原目录可运行”不能直接推出“干净克隆可运行”；多路线实施阶段会把这些隔离问题作为回归项处理，不会用上传研究资料来掩盖。

## 边界

- 原 Windows 与 WSL 项目保持只读。
- 真实 Step5 请求数：0。
- 真实 Worker 启动数：0。
- 新增正式证明发布数：0。
- 本提交是后续对照与回退点，不代表历史数学成果通过独立审查。
