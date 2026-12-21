# 离线验收说明

本文件只描述上传版可复现的离线工程验收。它不包含私有历史目录、真实模型回执、账本、日志或验收归档，也不宣称生产验收或全域审计通过。

## 最小验收

在仓库根目录使用本仓库的 Python 环境：

```powershell
.venv\Scripts\python -c "import rethlas_step5.joint_rerun as j; print(j.__file__)"
.venv\Scripts\python -m pytest -q tests/test_joint_p0_three.py tests/test_joint_night_26_review.py tests/test_joint_night_recovery.py tests/test_joint_replay.py tests/test_multiroute_core.py tests/test_package_resilience.py
```

导入路径必须指向当前 checkout。测试使用假传输、临时目录和脱敏回放数据，不调用真实模型、不读取真实额度、不启动旧驱动。

## 相关回归

修改包装器、回放 fixture 或交付脚本时，追加运行：

```powershell
.venv\Scripts\python -m pytest -q tests/test_joint_rerun.py tests/test_step5_wrapper_drill.py tests/test_step5_powershell_sse_integration.py tests/test_step5_transport_resilience.py tests/test_joint_acceptance.py tests/test_joint_resilience.py tests/test_resilience_delivery_scripts.py
```

## 端到端离线集成

```powershell
.venv\Scripts\python scripts/run_multiroute_integration.py --output work/integration-audit
```

输出目录必须为新目录或空目录。该入口只在最底层替换传输，不启动真实 Worker、正式验证、终审或数学发布。未提供私有历史时，相关历史检查保持 `blocked` 或 `incomplete`，不会提升为 `passed`。

## 判定边界

- 跳过、缺失历史或未执行的检查不等于通过。
- 工程测试通过不代表证明正确或模型输出可进入已证库。
- `RETHLAS_ALLOW_REAL_WORKER_TESTS` 必须保持未设置。
- 上传版没有本机实跑授权；真实并发、吞吐、证明质量和生产行为均未验证。
