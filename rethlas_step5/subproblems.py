from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List


SCHEMA_VERSION = 1


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class SubproblemStore:
    """One-level, restart-safe subproblem storage with a shared parent budget."""

    def __init__(
        self,
        root: Path,
        *,
        parent_id: str,
        parent_version: str,
        original_statement: str,
        max_active: int = 3,
        max_attempts: int = 2,
        depth: int = 1,
        request_budget: int = 10,
    ) -> None:
        self.root = Path(root)
        self.path = self.root / "subproblems.json"
        self.root.mkdir(parents=True, exist_ok=True)
        if self.path.is_file():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
            if self.state.get("parent_id") != parent_id or self.state.get("parent_version") != parent_version:
                raise ValueError("subproblem store belongs to a different parent version")
            if self.state.get("original_statement_sha256") != _sha256(original_statement):
                raise ValueError("original statement hash does not match the subproblem store")
            policy = self.state.setdefault("policy", {})
            persisted_budget = int(policy.get("request_budget", request_budget))
            reconciled_budget = min(persisted_budget, request_budget)
            if policy.get("request_budget") != reconciled_budget:
                policy["request_budget"] = reconciled_budget
                self.save()
            return
        if depth != 1:
            raise ValueError("only one level of subproblems is supported")
        self.state = {
            "schema_version": SCHEMA_VERSION,
            "parent_id": parent_id,
            "parent_version": parent_version,
            "original_statement": original_statement,
            "original_statement_sha256": _sha256(original_statement),
            "policy": {
                "max_active": max_active,
                "max_attempts": max_attempts,
                "depth": depth,
                "request_budget": request_budget,
                "shared_parent_budget": True,
                "auto_consumer": False,
            },
            "budget_used": 0,
            "stop_whole_rewrite": False,
            "items": [],
        }
        self.save()

    def save(self) -> None:
        self.path.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    def list(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self.state["items"])

    def budget_used(self) -> int:
        return int(self.state["budget_used"])

    def _fingerprint(self, spec: Dict[str, Any]) -> str:
        payload = {
            "parent_version": self.state["parent_version"],
            "statement": spec["statement"],
            "known_conditions": spec.get("known_conditions", []),
            "goal": spec["goal"],
            "quantifiers": spec.get("quantifiers", ""),
            "scale_or_region": spec.get("scale_or_region", ""),
        }
        return _sha256(_canonical(payload))

    def derive(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        number = int(spec["number"])
        if number < 1:
            raise ValueError("subproblem number must be positive")
        subproblem_id = f"{self.state['parent_id']}__G{number}"
        fingerprint = self._fingerprint(spec)
        existing = next((item for item in self.state["items"] if item["subproblem_id"] == subproblem_id), None)
        if existing is not None:
            if existing["fingerprint"] != fingerprint:
                raise ValueError("stable subproblem id already refers to a different gap")
            return copy.deepcopy(existing)
        active = [item for item in self.state["items"] if item["status"] not in {"resolved", "stopped_no_progress", "budget_exhausted"}]
        if len(active) >= int(self.state["policy"]["max_active"]):
            raise ValueError("active subproblem limit reached")
        item = {
            "subproblem_id": subproblem_id,
            "parent_id": self.state["parent_id"],
            "parent_version": self.state["parent_version"],
            "parent_statement_sha256": self.state["original_statement_sha256"],
            "number": number,
            "fingerprint": fingerprint,
            "title": spec.get("title", f"G{number}"),
            "statement": spec["statement"],
            "known_conditions": list(spec.get("known_conditions", [])),
            "goal": spec["goal"],
            "quantifiers": spec.get("quantifiers", ""),
            "scale_or_region": spec.get("scale_or_region", ""),
            "available_results": list(spec.get("available_results", [])),
            "references": list(spec.get("references", [])),
            "constraints": list(spec.get("constraints", [])),
            "shared_selection_id": spec.get("shared_selection_id"),
            "requires_same_selection_from": spec.get("requires_same_selection_from"),
            "depth": 1,
            "max_attempts": int(self.state["policy"]["max_attempts"]),
            "attempts": 0,
            "no_progress_streak": 0,
            "status": "pending_research",
            "history": [],
            "auto_consumer": False,
        }
        self.state["items"].append(item)
        self.save()
        return copy.deepcopy(item)

    def attempt_allowed(self, subproblem_id: str) -> bool:
        item = next((item for item in self.state["items"] if item["subproblem_id"] == subproblem_id), None)
        if item is None or self.state["stop_whole_rewrite"]:
            return False
        return (
            item["status"] not in {"resolved", "stopped_no_progress", "budget_exhausted"}
            and int(item["attempts"]) < int(item["max_attempts"])
            and self.budget_used() < int(self.state["policy"]["request_budget"])
        )

    def record_attempt(self, subproblem_id: str, outcome: str, *, new_derivation: bool) -> bool:
        if not self.attempt_allowed(subproblem_id):
            raise ValueError("subproblem attempt is not allowed")
        item = next(item for item in self.state["items"] if item["subproblem_id"] == subproblem_id)
        item["attempts"] += 1
        item["history"].append({"attempt": item["attempts"], "outcome": outcome, "new_derivation": bool(new_derivation)})
        self.state["budget_used"] += 1
        if outcome == "resolved":
            item["status"] = "resolved"
        elif outcome == "failed" and not new_derivation:
            item["no_progress_streak"] += 1
        else:
            item["no_progress_streak"] = 0
        if item["no_progress_streak"] >= 2:
            item["status"] = "stopped_no_progress"
            self.state["stop_whole_rewrite"] = True
        elif self.budget_used() >= int(self.state["policy"]["request_budget"]):
            item["status"] = "budget_exhausted"
        self.save()
        return self.stop_whole_rewrite()

    def record_observation(
        self,
        subproblem_id: str,
        source: str,
        *,
        new_derivation: bool,
        proof_sha256: str | None = None,
        statement_sha256: str | None = None,
        verdict: str | None = None,
    ) -> bool:
        item = next((item for item in self.state["items"] if item["subproblem_id"] == subproblem_id), None)
        if item is None or self.state["stop_whole_rewrite"]:
            raise ValueError("subproblem observation is not accepted")
        entry = {"observation": source, "new_derivation": bool(new_derivation), "request_budget_consumed": 0}
        if proof_sha256 is not None:
            entry["proof_sha256"] = proof_sha256
        if statement_sha256 is not None:
            entry["statement_sha256"] = statement_sha256
        if verdict is not None:
            entry["verdict"] = verdict
        item["history"].append(entry)
        if not new_derivation:
            item["no_progress_streak"] += 1
        else:
            item["no_progress_streak"] = 0
        if item["no_progress_streak"] >= 2:
            item["status"] = "stopped_no_progress"
            self.state["stop_whole_rewrite"] = True
        self.save()
        return self.stop_whole_rewrite()

    def stop_whole_rewrite(self) -> bool:
        return bool(self.state["stop_whole_rewrite"])


def render_subproblem_markdown(item: Dict[str, Any]) -> str:
    lines = [
        f"# Problem: {item['subproblem_id']}",
        "",
        f"母题版本：`{item['parent_version']}`；断点指纹：`{item['fingerprint'][:12]}`。",
        "",
        "## Statement",
        item["statement"],
        "",
        "## Assumptions",
    ]
    lines.extend(f"- {value}" for value in item["known_conditions"])
    if item.get("quantifiers"):
        lines.append(f"- 关键量词：{item['quantifiers']}")
    if item.get("scale_or_region"):
        lines.append(f"- 尺度或区域：{item['scale_or_region']}")
    lines.extend(["", "## Goal", item["goal"], "", "## Available Results"])
    lines.extend(f"- {value}" for value in item["available_results"] or ["无已批准前置结果；不得借用母题结论。"])
    lines.extend(["", "## References"])
    lines.extend(f"- {value}" for value in item["references"] or ["来源待核。"])
    lines.extend(["", "## Constraints"])
    lines.extend(f"- {value}" for value in item["constraints"])
    if item.get("shared_selection_id"):
        lines.append(f"- 共同选球标识：`{item['shared_selection_id']}`；G2/G3 必须使用 G1 选出的同一组球和同一子列。")
    if item.get("requires_same_selection_from"):
        lines.append(f"- 选球来源：`{item['requires_same_selection_from']}`；不得另行选球。")
    return "\n".join(lines) + "\n"


def _selection_id(store: SubproblemStore) -> str:
    return f"{store.state['parent_id']}__selection_{_sha256(store.state['parent_version'])[:8]}"


def build_v4_04_subproblems(store: SubproblemStore) -> List[Dict[str, Any]]:
    selection_id = _selection_id(store)
    first_id = f"{store.state['parent_id']}__G1"
    specs = [
        {
            "number": 1,
            "title": "几何定位与共同选球",
            "statement": "在不能直接得到母球末端距离趋零的分支上，抽子列寻找固定有限个 H_{i,n}⊂B_n，共同半径满足 sqrt(ell_n) << r_n << Lambda_n，球心间距远大于半径，且各子球起点距离趋零。",
            "known_conditions": ["原题的热流、碰撞和近极小假设", "不得使用长度下界或 V4_05 倒推"],
            "goal": "给出可供 G2/G3 共同使用的有限组球、半径、球心和子列。",
            "quantifiers": "先固定坏区间分支，再抽子列；有限个球的下标与子列必须一起确定。",
            "scale_or_region": "sqrt(ell_n) << r_n << Lambda_n；H_{i,n}⊂B_n",
            "references": ["V4_04 历史空响应记录", "执行书第 5.3 节"],
            "constraints": ["不得把母球结论作为输入", "不得预设非零主体", "G2/G3 必须复用本次选球"],
            "shared_selection_id": selection_id,
        },
        {
            "number": 2,
            "title": "同一组球的球外能量",
            "statement": "对 G1 选出的同一组球逐个证明 liminf_n D(u(s_n);B_n\\setminus H_{i,n}) ≥ D_*。",
            "known_conditions": ["G1 的共同选球", "原题可用的能量与动力学假设"],
            "goal": "处理最大尺度驻解再次分裂或归一化弱极限为零的情况，得到球外能量下界。",
            "quantifiers": "对 G1 的每一个固定有限 i 和同一子列成立。",
            "scale_or_region": "B_n\\setminus H_{i,n}",
            "references": ["V4_04__G1", "执行书第 5.3 节"],
            "constraints": ["必须引用 G1 的同一组球", "不得另选不相容子列", "不得预设非零主体"],
            "shared_selection_id": selection_id,
            "requires_same_selection_from": first_id,
        },
        {
            "number": 3,
            "title": "同一组球的末端胶合",
            "statement": "在任意进一步子列上，若 G1 选出的所有子球末端距离趋零，则母球末端距离趋零。",
            "known_conditions": ["G1 的共同选球", "G2 的球外控制"],
            "goal": "说明子球外的控制如何得到母球末端距离趋零，并核查进一步子列是否相容。",
            "quantifiers": "任意进一步子列；球组仍为 G1 的同一组球。",
            "scale_or_region": "子球末端与母球末端",
            "references": ["V4_04__G1", "V4_04__G2", "执行书第 5.3 节"],
            "constraints": ["必须引用 G1 的同一组球和同一子列", "不得使用 V4_05 或长度下界倒推", "三项不相容时母题保持未解"],
            "shared_selection_id": selection_id,
            "requires_same_selection_from": first_id,
        },
    ]
    return [store.derive(spec) for spec in specs]


def build_v4_03_subproblems(store: SubproblemStore) -> List[Dict[str, Any]]:
    specs = [
        {
            "number": 1,
            "title": "好端一的局部 E→D",
            "statement": "在第一个好端，把局部 E 转换为 D，写出精确估计、常数依赖和适用假设。",
            "known_conditions": ["V4_03 原题假设", "当前端已有的局部控制"],
            "goal": "得到该端的局部 D 结论，明确不能直接传播的部分。",
            "quantifiers": "保留原题中子列、尺度和常数顺序。",
            "scale_or_region": "第一个好端",
            "references": ["V4_03 路由超时记录", "执行书第 5.3 节"],
            "constraints": ["不得直接传播 D", "不得把 E 的传播当作已证"],
        },
        {
            "number": 2,
            "title": "好端二的局部 E→D",
            "statement": "在第二个好端，把局部 E 转换为 D，写出精确估计、常数依赖和适用假设。",
            "known_conditions": ["V4_03 原题假设", "当前端已有的局部控制"],
            "goal": "得到该端的局部 D 结论，明确不能直接传播的部分。",
            "quantifiers": "保留原题中子列、尺度和常数顺序。",
            "scale_or_region": "第二个好端",
            "references": ["V4_03 路由超时记录", "执行书第 5.3 节"],
            "constraints": ["不得直接传播 D", "不得把 E 的传播当作已证"],
        },
        {
            "number": 3,
            "title": "E 的传播条件",
            "statement": "列出把一个好端的局部 E 传播到另一处所需的全部条件，并给出可核对的传播估计。",
            "known_conditions": ["两个好端的局部 E", "原题中实际可用的动力学信息"],
            "goal": "证明传播条件或明确指出第一个无法推出的步骤。",
            "quantifiers": "对同一构型、参数和子列成立。",
            "scale_or_region": "两个好端之间",
            "references": ["V4_03__G1", "V4_03__G2", "执行书第 5.3 节"],
            "constraints": ["不得直接传播 D", "不得借用母题结论", "条件不足时只保存研究记录"],
        },
    ]
    return [store.derive(spec) for spec in specs]
