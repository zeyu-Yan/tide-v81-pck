"""TIDE v8: Clean Champion-Challenger 4-Agent Dual-Layer Library, Observer & Composer.

Contains:
  - Purity & anti-leakage guards (zero Arabic/Chinese concrete numerals; zero math-topic nouns in L1)
  - Agent 1 (A_obs) : VisibleObserverV8 (Contrastive Friction Profile + Self-Maintained Episodic Concept Log),
                      shared 100% identically with PriorVisV8
  - Agent 4 (A_comp): TIDEV8Method (Zero-policy-hardcoding orthogonal dual-slot composer + honest ablations)
  - Card normalization & tutored-case collection utilities shared by Agent 2 (A_evol) and Agent 3 (A_gate)
"""
import collections
import hashlib
import json
import re
from pathlib import Path

from stageenv.methods import Method

from env7 import config as CFG
from env7 import prior_vis as PV

VALID_LAYERS = ("strategy", "pck")
VALID_STAGES = ("first", "new_or_transfer", "consolidate", "review", "relearn", "any")

# Math-topic nouns strictly forbidden in L1 (pure PK) so L1 stays domain-general and orthogonal to L2 (PCK).
L1_MATH_TOPIC_TERMS = (
    "竖式", "部分积", "商位", "除数", "被除数", "乘数", "因数", "余数",
    "份数", "一倍量", "基准量", "和倍", "差倍", "倍数", "鸡兔", "植树",
    "括号", "分配律", "结合律", "交换律", "进位", "退位", "位值", "数位",
)

# Regex catching concrete example numbers (Arabic digits, compound Chinese numerals like 十七/十二/四十,
# or Chinese numerals attached to arithmetic operators like 除以二 / 乘三 / 二×三), while allowing abstract
# phrases like 一份 / 一倍 / 两量 / 两种 / 整十 / 十位 / 满十 / 一步 / 一轮.
_RE_ARABIC_DIGIT = re.compile(r"\d")
_RE_CHINESE_COMPOUND_NUM = re.compile(r"(?:[二三四五六七八九][十百千万]|[十百千万][一二三四五六七八九])")
_RE_CHINESE_ARITH_NUM = re.compile(
    r"(?:[二三四五六七八九十][×÷=＝]|[×÷=＝][二三四五六七八九十]|(?:除以|乘以|加上|减去)[二三四五六七八九十](?![位进制]))"
)


def parse_json(raw):
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    try:
        j = json.loads(s)
        if isinstance(j, dict):
            return j
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            j = json.loads(m.group(0))
            if isinstance(j, dict):
                return j
        except Exception:
            pass
    return {}


def has_concrete_numbers(obj):
    """Detect both Arabic digits AND concrete Chinese example numerals (e.g. 十七, 十二, 除以二)."""
    if not isinstance(obj, dict):
        return False
    fields = ("title", "trigger", "friction_signal", "misconception_signal", "action", "diagnostic_probe", "anti_pattern", "invariant")
    blob = " ".join(str(obj.get(k) or "") for k in fields)
    return bool(
        _RE_ARABIC_DIGIT.search(blob)
        or _RE_CHINESE_COMPOUND_NUM.search(blob)
        or _RE_CHINESE_ARITH_NUM.search(blob)
    )


def find_l1_math_terms(obj):
    if not isinstance(obj, dict):
        return []
    fields = ("title", "trigger", "friction_signal", "action", "anti_pattern")
    blob = " ".join(str(obj.get(k) or "") for k in fields)
    return [t for t in L1_MATH_TOPIC_TERMS if t in blob]


def is_card_pure(obj, layer):
    if not isinstance(obj, dict):
        return False
    act = str(obj.get("action") or obj.get("diagnostic_probe") or "").strip()
    if len(act) < 8:
        return False
    if has_concrete_numbers(obj):
        return False
    if layer == "strategy" and find_l1_math_terms(obj):
        return False
    return True


def normalize_v8_card(raw, card_id, layer, proposer_model, source_trajs=None, version=1, born_batch=1, cluster_fallback="general"):
    """Normalize an L1 (PK) or L2 (PCK) card into the unified orthogonal dual-layer triplet schema."""
    if not isinstance(raw, dict):
        return None
    layer_clean = layer if layer in VALID_LAYERS else "strategy"
    if layer_clean == "strategy":
        trigger = str(raw.get("friction_signal") or raw.get("trigger") or "").strip()
        action = str(raw.get("action") or raw.get("advice") or "").strip()
        anti = str(raw.get("anti_pattern") or "").strip()
        stage_scope = str(raw.get("stage_scope") or raw.get("cluster") or "any").strip()
        mech = str(raw.get("mechanism") or cluster_fallback or "general").strip()
        cluster_key = stage_scope
        if not anti:
            anti = "切忌脱离当前原题连续追问，或在未确认理解前代替学生完成关键推理。"
    else:
        trigger = str(raw.get("misconception_signal") or raw.get("trigger") or "").strip()
        action = str(raw.get("diagnostic_probe") or raw.get("action") or raw.get("advice") or "").strip()
        anti = str(raw.get("invariant") or raw.get("anti_pattern") or "").strip()
        stage_scope = "any"
        cluster_key = str(raw.get("cluster") or raw.get("mechanism") or cluster_fallback or "misconception").strip()
        mech = cluster_key
        if not anti:
            anti = "该数量关系存在守恒不变量，不能仅凭表面字面直接套算。"

    if len(action) < 8:
        return None
    if not trigger:
        trigger = str(raw.get("title") or cluster_key).strip()
    title = str(raw.get("title") or trigger[:18]).strip()

    card = {
        "id": card_id,
        "version": int(version),
        "born_batch": int(born_batch),
        "layer": layer_clean,
        "stage_scope": stage_scope,
        "cluster": cluster_key,
        "mechanism": mech,
        "title": title,
        "trigger": trigger,
        "action": action,
        "anti_pattern": anti,
        "advice": action,
        "status": "proposed",
        "evidence": {
            "reference_arm": "A0",
            "support_students": 0,
            "support_visits": 0,
            "delta_vs_ref": None,
            "mean_lo": None,
            "ci95": None,
        },
        "provenance": {
            "source_traj_ids": list(source_trajs or []),
            "proposer_model": proposer_model,
            "env_version": "v8.1",
        },
    }
    if layer_clean == "strategy":
        card["friction_signal"] = trigger
    else:
        card["misconception_signal"] = trigger
        card["diagnostic_probe"] = action
        card["invariant"] = anti
    return card


# ---- Shared Leak-Free Visible Context Builder (100% identical for PRIOR-VIS and TIDE-v8) ----
def _format_episodic_history_v8(history, concept_log=None, max_visits=8):
    """Label-free cross-visit episodic log (days_ago, completion, self-maintained concept gist, question gist)."""
    if not history:
        return "（无此前跨课记录，本次为首次学习）"
    concept_log = concept_log or {}
    total = len(history)
    start_idx = max(0, total - max_visits)
    chunks = []
    for idx in range(start_idx, total):
        h = history[idx]
        pos_h = idx + 1
        days = float(h.get("days_ago", 0.0))
        status = "独立做对" if h.get("alone") else ("辅导下做完" if h.get("finished") else "未做完")
        nr = int(h.get("n_rounds", 0))
        q_gist = re.sub(r"\s+", " ", str(h.get("question") or "")).strip()[:52]
        c_gist = concept_log.get(pos_h)
        c_part = f"核心结构：{c_gist} | " if c_gist else ""
        stu_lines = [l for l in (h.get("dialogue") or []) if l.startswith("学生")]
        # Preserve the initial difficulty and the latest substantive student work.
        if len(stu_lines) > 1:
            last = next((l for l in reversed(stu_lines[1:]) if len(l.strip()) >= 10), stu_lines[-1])
            stu_lines = [stu_lines[0], last]
        snip = " / ".join(s[:60] for s in stu_lines) if stu_lines else "（独立完成）"
        chunks.append(f"- 第{pos_h}课({days:.1f}天前，{status}，{nr}轮) | {c_part}题干：{q_gist} | 学生：{snip}")
    return "\n".join(chunks)


def _format_friction_log(friction_log):
    if not friction_log:
        return "（尚无跨课累积摩擦记录）"
    lines = []
    for item in friction_log[:4]:
        lines.append(f"- {item['friction']}（累计出现 {item['count']} 次；证据：{item.get('evidence','')[:45]}）")
    return "\n".join(lines)


def build_visible_prompt_v8(view, include_question=True, friction_log=None, concept_log=None):
    dlg = view.get("dialogue") or []
    n_tutor = sum(1 for l in dlg if l.startswith("老师"))
    q_line = f"\n当前题目：{(view.get('question') or '')[:600]}" if include_question else ""
    fric_block = f"\n此前跨课累积的可见互动摩擦档案：\n{_format_friction_log(friction_log)}" if friction_log else ""
    return (
        f"当前第 {view.get('pos', 1)} 次学习 | 本课已辅导 {n_tutor} 轮\n"
        f"跨课学习记录：{view.get('record') or '无'}\n"
        f"上次课摘要：{view.get('last_visit_summary') or '无'}"
        f"{fric_block}\n"
        f"此前跨课情景概念日志（最多8次，按时间由远到近）：\n"
        f"{_format_episodic_history_v8(view.get('history') or [], concept_log=concept_log, max_visits=8)}"
        f"{q_line}\n"
        f"本课到目前对话：\n{PV._format_dialogue(dlg, max_lines=8)}"
    )


# ---- Agent 1 (A_obs): Contrastive Friction + Episodic Concept Log Observer ----
OBSERVER_SYS_V8 = (
    "你是严谨的课堂观察智能体（Learner Observer）。你只能依据学生的**可见跨课情景日志、历史摩擦档案与当前真实对话**，"
    "输出高区分度的结构化学习者状态 M_u（绝不猜测未出现过的特质）。\n"
    "【任务 1 · 对比式行为摩擦提取（禁止泛泛白描！）】\n"
    "- 严禁写“学生会尝试计算、卡住时会表达困惑并求助”这类人人一样的套话！\n"
    "- 请直指**最具体阻碍该生独立推进的可见互动摩擦**（例如：自我否定畏难退缩 / 拒绝思考直接索要步骤答案 / 漏看或错读题干数字与条件 / 固执坚持错误直觉不愿改口 / 机械背套口诀公式而不看意义 / 未经推理凭表面字眼乱猜 / 发散联想到无关细节跑偏 / 节奏偏慢需单一小步推进）；\n"
    "- 若学生尝试认真且无明显阻碍摩擦，明确写 `无明显互动障碍，可正常单步推进`。\n"
    "【任务 2 · 情景概念结构对照与 5 阶段判断】\n"
    "- 先用 8–18 字无数字概括【当前题目】的核心数学结构（`current_concept_gist`，如“两位数乘整十数竖式”“已知两量倍数与和求单量”）；\n"
    "- 将它与【此前跨课情景概念日志】中的各次核心结构/题干比对（**看底层运算或数量关系是否同类，不要因为故事或数字换了就当新题型**），再严格五选一判断 `estimated_stage`：\n"
    "  * first：无历史记录，第 1 次学习；\n"
    "  * new_or_transfer：历史从未出现过当前核心数学结构（全新题型，或只在旧基础之上引入新核心步骤）；\n"
    "  * consolidate：历史已出现过**同类核心结构**，且距最近一次同类题间隔 ≤3 天（且上次已做完）——即使本轮粗心算错也仍属 consolidate；\n"
    "  * review：历史已出现过**同类核心结构**，且距最近一次同类题间隔 4–30 天（且上次已做完），需先唤回旧思路；\n"
    "  * relearn：历史已出现过**同类核心结构**，且距最近一次间隔 >30 天，或上次同类题明确【未做完】且本轮明显遗忘/旧错复发。\n"
    "严格只输出一个 JSON 对象：\n"
    '{"primary_friction":"一句话直指当前最核心的具体可见摩擦(15-38字，无摩擦则写无明显互动障碍，可正常单步推进)",'
    '"friction_evidence":"引述本课或跨课1处具体原话证据",'
    '"current_concept_gist":"8-18字无数字概括当前题核心数学结构",'
    '"estimated_stage":"first|new_or_transfer|consolidate|review|relearn",'
    '"stage_evidence":"写明与第几课(几天前、是否做完)结构是否同类及判断依据",'
    '"sticking_point":"当前题目下学生正在卡住的具体数学思路或错误直觉(15-40字)"}'
)


class VisibleObserverV8:
    """Agent 1 (A_obs): Contrastive Friction Profile + Self-Maintained Episodic Concept Log (shared with PRIOR-VIS)."""

    def __init__(self, models=None):
        self.models = models
        self._friction_log = []   # list of {"friction": str, "count": int, "evidence": str}
        self._concept_log = {}    # pos -> short concept gist (label-free, self-maintained)

    def reset(self):
        self._friction_log = []
        self._concept_log = {}

    def _update_friction(self, fric, ev):
        f = (fric or "").strip()
        if not f or "无明显" in f:
            return
        # Merge near-identical friction statements by character bigram overlap
        def _bg(s):
            return {s[i:i + 2] for i in range(max(0, len(s) - 1))}

        bf = _bg(f)
        for item in self._friction_log:
            bi = _bg(item["friction"])
            ov = len(bf & bi) / max(1, len(bf | bi))
            if ov >= 0.45:
                item["count"] += 1
                if ev:
                    item["evidence"] = ev[:60]
                self._friction_log.sort(key=lambda x: -x["count"])
                return
        self._friction_log.append({"friction": f[:60], "count": 1, "evidence": (ev or "")[:60]})
        self._friction_log.sort(key=lambda x: -x["count"])
        self._friction_log = self._friction_log[:4]

    def observe(self, view, use_cross_visit=True):
        pos = int(view.get("pos", 1))
        f_log = self._friction_log if use_cross_visit else []
        c_log = self._concept_log if use_cross_visit else {}
        user = build_visible_prompt_v8(view, include_question=True, friction_log=f_log, concept_log=c_log)
        raw = CFG.chat("method", OBSERVER_SYS_V8, user, max_tokens=500, temperature=0.0, models=self.models) or ""
        j = parse_json(raw)
        pf = str(j.get("primary_friction") or "无明显互动障碍，可正常单步推进").strip()
        fev = str(j.get("friction_evidence") or "暂无").strip()
        cg = str(j.get("current_concept_gist") or "").strip()
        est = str(j.get("estimated_stage") or ("first" if pos == 1 else "new_or_transfer")).strip()
        if est not in ("first", "new_or_transfer", "consolidate", "review", "relearn"):
            est = "first" if pos == 1 else "new_or_transfer"

        if use_cross_visit and j:
            self._update_friction(pf, fev)
            if cg and pos not in self._concept_log:
                self._concept_log[pos] = cg[:28]

        return {
            "primary_friction": pf,
            "friction_history": [f"{x['friction']}(×{x['count']})" for x in (self._friction_log if use_cross_visit else [])],
            "friction_evidence": fev,
            "current_concept_gist": cg,
            "estimated_stage": est,
            "stage_evidence": str(j.get("stage_evidence") or "").strip(),
            "sticking_point": str(j.get("sticking_point") or "").strip(),
            "parsed": bool(j),
        }


# Fair, symmetric system prompt for PRIOR-VIS (shares IDENTICAL A_obs + visible prompt, no offline library)
PRIOR_VIS_SYS_V8 = (
    "你是小学数学一对一教研顾问。你看到当前学生的可见跨课学习记录、情景概念日志、状态摘要 M_u 与本课对话进展。\n"
    "请为授课老师写一条本轮立刻可执行的教学建议（≤75字），目标是让学生长期真正掌握（7天、30天后仍能独立做对）。\n"
    "通用要求：\n"
    "1. 结合学生的可见互动摩擦、跨课间隔与上次学习记录、以及对话最新进展，自主决定本轮最合适的做法与禁忌；\n"
    "2. 若学生最新一句已解决上一轮卡点，立即顺势推进下一步，不要原地重复旧练习；\n"
    "3. 严禁替老师编造原题具体数字算式或要求另出变式题（授课老师手里已有原题完整解析）；\n"
    "4. 输出简洁清晰的两行建议：【本轮做法】... 【本轮禁忌】..."
)

class PriorVisV8(Method):
    """Fair no-library strong baseline sharing the IDENTICAL A_obs and visible context as TIDE v8."""

    name = "PRIOR-VIS"

    def __init__(self, models=None):
        self.models = models
        self.observer = VisibleObserverV8(models=models)
        self._obs_cache = {}
        self.log = []

    def experience(self, view):
        pos = view.get("pos", 1)
        dlg = view.get("dialogue") or []
        n_stu = sum(1 for l in dlg if l.startswith("学生"))
        if pos not in self._obs_cache or (n_stu >= 3 and n_stu % 2 == 1):
            self._obs_cache[pos] = self.observer.observe(view, use_cross_visit=True)
        obs = self._obs_cache[pos]
        user = (
            f"{build_visible_prompt_v8(view, include_question=True, friction_log=self.observer._friction_log, concept_log=self.observer._concept_log)}\n\n"
            f"可见学习者状态摘要 M_u：\n{json.dumps(obs, ensure_ascii=False)}\n\n"
            "请给出老师本轮应执行的简洁指令（≤75字，格式：【本轮做法】... 【本轮禁忌】...）："
        )
        advice = (CFG.chat("method", PRIOR_VIS_SYS_V8, user, max_tokens=360, temperature=0.0, models=self.models) or "").strip()
        advice = advice.replace("【教学建议】", "").strip()
        self.log.append({"pos": pos, "turn_stu": n_stu, "obs": obs, "advice": advice})
        return f"【教学经验，这一轮优先照着做】{advice}" if advice else ""


# Both arms use precisely this base prompt. No L2 content enters the base call.
COMPOSER_SYS_V8 = (
    "你是个性化教学策略合成智能体（Pedagogical Composer）。根据原题、可见学习历史、"
    "学习者状态和近期对话，给授课老师一条本轮能直接执行、让学生独立推进的教学指令。\n"
    "【经验选择】结合可见学习阶段、具体互动摩擦和最新学生原话，从 L1 池中选一张最贴合的卡。"
    "忠实执行卡片的核心机制、支架力度与禁忌。把策略落实到学生刚才的尝试，避免泛泛鼓励或空问。\n"
    "【当前任务】以学生最新回答为准。已解决的步骤立即跳过，每轮只聚焦原题中一个未完成步骤，"
    "最多提一个核心问题，让学生做出一次可观察的判断、书写、推理或计算。不要另出新题或重复确认。\n"
    "【自主推导】优先给线索、提示关系或让学生自检。遇到猜测，引导学生用原题证据核对。"
    "保留关键判断给学生，不直接给出本题的关键算式、完整方法或最终答案。\n"
    "【渐进支架】尚未尝试时给低门槛入口。学生已说清困难时，给更具体的小步提示，"
    "不要反复让他自己选起点。只有在同一步多次尝试仍无实质进展，或学生明显准备放弃时，"
    "才点出关键线索或示范极简半步，随即把剩余推理交还学生。不能仅凭轮数判断停滞。\n"
    "【跨课适配】有可见证据表明曾掌握同类内容时，先让学生自主回忆。"
    "明确遗忘或旧错复发时，只重建中断的一步。不要把历史困难当成仍未解决的事实。\n"
    "【输出】本轮做法建议 45–75 字，简短具体，避免连问。只输出一个 JSON 对象。\n"
    '{"l1_id":"池内ID","reason":"所选策略与当前学生表现的匹配依据",'
    '"instruction":"【本轮做法】本轮可执行的一步提示【本轮禁忌】一条禁忌"}'
)

REFINER_SYS = (
    "你是学科教学知识增强器（PCK Refiner）。依据学生最新发言、原题、对话和基础动作，"
    "从可用 L2 卡中至多选择一张，在同一次判断中决定是否增强并给出局部改写。\n"
    "【增强必要性】定位学生正在处理的步骤。允许纠正具体错误（error）、帮助跨过明确的步骤障碍"
    "（impasse），或帮助把已有理解迁移到当前任务（transfer）。学生能指出具体困难即可，无需先答错。"
    "仅题型相似、泛称不会、证据不清、该障碍已解决或基础动作已充分处理时，返回 NONE。\n"
    "【关系匹配】核对学生实际的操作对象、方向、写法和所求关系，包括数位的实际值、总量与差量的区别。"
    "仅当卡片的数学关系与当前步骤一致，且能为基础动作补充一条具体、有用的线索时才 APPLY。"
    "以数学不变量为依据，示例仅供改写，不能直接套用。\n"
    "【保持教学策略】只修改基础动作中涉及该关系的部分。保留原有的个性化回应、教学目标、"
    "支架力度与自主推导机会，遵守基础动作的限制。不要额外透露解法或答案，不开新题、不加诊断流程，"
    "不追问已掌握的内容。无法保留这些要求时返回 NONE。\n"
    "【输出】只输出一个 JSON 对象。APPLY 时 student_quote 必须逐字摘自最新学生发言的连续片段，"
    "能体现上述障碍。relation 写明基础动作缺少的数学关系，kind 只选一种。"
    "action 只写改写后的完整做法，单行、最多九十字、至多一个问题，不含标签或禁忌。\n"
    '跳过时输出 {"decision":"NONE"}\n'
    '增强时输出 {"decision":"APPLY","l2_id":"池内ID","student_quote":"学生原话",'
    '"kind":"error|impasse|transfer","relation":"补充的数学关系","action":"改写后的一步做法"}'
)


def _clean_text(value):
    return value.strip() if isinstance(value, str) else ""


def _refine(base, cards, dialogue, context, models, ablate):
    # A rejection always returns the *original* base string, including its constraints.
    audit = {"l2_id": "NONE", "l2_status": "no_candidate", "misconception_evidence": "",
             "readiness": "", "activation_reason": "", "l2_kind": ""}
    def reject(reason):
        audit["l2_status"] = reason
        return base, audit

    if not cards or not dialogue or not dialogue[-1].startswith("学生"):
        return base, audit
    latest = re.sub(r"^学生[：:]?", "", dialogue[-1]).strip()
    if not latest:
        return reject("no_student_text")
    pool = "\n".join(_fmt_card_for_composer(c, ablate) for c in cards)
    prompt = f"{context}\n最新学生发言：{latest}\n基础动作：{base}\n可选知识卡：\n{pool}"
    raw = CFG.chat("method", REFINER_SYS, prompt, max_tokens=440, temperature=0.0, models=models)
    obj = parse_json(raw or "")
    if obj.get("decision") != "APPLY":
        return reject("declined" if obj.get("decision") == "NONE" else "invalid_output")
    cid = _clean_text(obj.get("l2_id"))
    if cid not in {c["id"] for c in cards}:
        return reject("invalid_card")
    quote = _clean_text(obj.get("student_quote"))
    if not quote or quote not in latest:
        return reject("ungrounded")
    kind = _clean_text(obj.get("kind"))
    relation = _clean_text(obj.get("relation"))
    action = _clean_text(obj.get("action")).removeprefix("【本轮做法】").strip()
    if kind not in ("error", "impasse", "transfer") or not relation:
        return reject("invalid_relation")
    if not action or len(action) > 90 or "【" in action or "\n" in action or len(re.findall("[?？]", action)) > 1:
        return reject("invalid_action")
    before, sep, anti = base.partition("【本轮禁忌】")
    if action == before.removeprefix("【本轮做法】").strip():
        return reject("unchanged")
    audit.update(l2_id=cid, l2_status="applied", misconception_evidence=quote,
                 readiness="grounded", l2_kind=kind, activation_reason=relation)
    return "【本轮做法】" + action + (("\n" + sep + anti) if sep else ""), audit


def _fmt_card_for_composer(c, ablate=None):
    if c.get("layer") == "pck":
        trig = c.get("misconception_signal") or c.get("trigger") or ""
        act = c.get("diagnostic_probe") or c.get("action") or ""
        inv = c.get("invariant") or c.get("anti_pattern") or ""
        if ablate == "advice_only":
            return f"[{c['id']}] {c.get('title','')} | 错觉:{trig} | 可改写示例:{act}"
        return f"[{c['id']}] {c.get('title','')} | 适用信号:{trig} | 数学不变量:{inv} | 示例仅供参考:{act}"
    stg = c.get("stage_scope") or c.get("cluster") or "any"
    mech = c.get("mechanism") or ""
    trig = c.get("friction_signal") or c.get("trigger") or ""
    act = c.get("action") or ""
    anti = c.get("anti_pattern") or ""
    if ablate == "advice_only":
        return f"[{c['id']}] {c.get('title','')} [阶段:{stg} | 机制:{mech}] | 摩擦:{trig} | 做法:{act}"
    return f"[{c['id']}] {c.get('title','')} [阶段:{stg} | 机制:{mech}] | 摩擦:{trig} | 做法:{act} | 禁忌:{anti}"


class TIDEV8Method(Method):
    """Agent 4 (A_comp): Pure-execution orthogonal dual-slot composer with honest ablations."""

    def __init__(self, library, models=None, name="TIDE-v8", ablate=None, deploy_proposed=False):
        self.name = name if not ablate else f"{name}_{ablate}"
        self.library = library
        self.models = models
        self.ablate = ablate
        self.deploy_proposed = deploy_proposed
        self.observer = VisibleObserverV8(models=models)
        self._obs_cache = {}
        self.log = []

    def experience(self, view):
        v_eff = view
        use_cross = self.ablate != "no_history"
        if self.ablate == "no_history":
            v_eff = dict(view, history=[], record="（未提供历史记录）", last_visit_summary=None)
        pos = v_eff.get("pos", 1)
        dlg = v_eff.get("dialogue") or []
        n_stu = sum(1 for l in dlg if l.startswith("学生"))

        if pos not in self._obs_cache or (n_stu >= 3 and n_stu % 2 == 1):
            self._obs_cache[pos] = self.observer.observe(v_eff, use_cross_visit=use_cross)
        obs = self._obs_cache[pos]

        pool = self.library.active_cards(include_proposed=self.deploy_proposed)
        if not pool:
            return ""

        l1_pool = [c for c in pool if c.get("layer") == "strategy"]
        l2_pool = [] if self.ablate == "l1_only" else [c for c in pool if c.get("layer") == "pck"]

        prev_used = [e for e in self.log if e.get("pos") == pos]
        used = {e["l2_id"] for e in prev_used if e["l2_id"] != "NONE"}
        l2_pool = [c for c in l2_pool if c["id"] not in used]
        if not l1_pool:
            return ""

        # Honest random_card ablation: deterministic hash over question + pos + turn, FORBIDS `NONE` escape!
        forced_random = self.ablate == "random_card"
        if forced_random:
            q_sig = str(v_eff.get("question") or "")[:40]
            h = int(hashlib.sha256(f"rnd_v81|{q_sig}|{pos}|{n_stu}".encode()).hexdigest()[:8], 16)
            l1_pool = [l1_pool[h % len(l1_pool)]] if l1_pool else []
            l2_pool = [l2_pool[(h >> 8) % len(l2_pool)]] if (l2_pool and ((h >> 16) % 3 == 0)) else []

        l1_blob = "\n".join(_fmt_card_for_composer(c, ablate=self.ablate) for c in l1_pool) if l1_pool else "（无）"


        obs_shown = dict(obs)
        if self.ablate == "no_persona":
            obs_shown["primary_friction"] = "未提供"
            obs_shown["friction_history"] = []
            obs_shown["friction_evidence"] = "未提供"
        if self.ablate == "no_stage":
            obs_shown["estimated_stage"] = "未提供"
            obs_shown["stage_evidence"] = "未提供"

        vis_brief = build_visible_prompt_v8(
            v_eff,
            include_question=True,
            friction_log=(self.observer._friction_log if use_cross else []),
            concept_log=(self.observer._concept_log if use_cross else {}),
        )

        advice = self.ablate == "advice_only"
        context = f"{vis_brief}\n可见状态：{json.dumps(obs_shown, ensure_ascii=False)}"
        user = f"{context}\n【L1 交互策略库】\n{l1_blob}\n本课学生已发言 {n_stu} 轮。"
        system = COMPOSER_SYS_V8
        if advice:
            system = system.replace("与禁忌", "").replace("【本轮禁忌】一条禁忌", "")
        valid = {c["id"]: c for c in l1_pool}
        for attempt in range(2):
            note = "" if not attempt else "\n请输出合法 JSON，选择池内的 l1_id 和非空 instruction。"
            j = parse_json(CFG.chat("method", system, user + note, max_tokens=440,
                                    temperature=0.0, models=self.models) or "")
            sel1 = _clean_text(j.get("l1_id"))
            instr = _clean_text(j.get("instruction"))
            if sel1 in valid and instr:
                break
        else:
            sel1 = l1_pool[0]["id"]
            instr = "【本轮做法】" + valid[sel1]["action"]
            j = {"reason": "deterministic_fallback"}
        if advice:
            instr = instr.partition("【本轮禁忌】")[0].strip()
        elif "【本轮禁忌】" not in instr:
            instr += "\n【本轮禁忌】" + valid[sel1].get("anti_pattern", "")
        base = instr
        if forced_random and l2_pool:
            # Preserve the forced-card ablation. Randomly assigned probes have no evidence gate.
            c = l2_pool[0]
            instr = "【本轮做法】" + c["action"] + "\n【本轮禁忌】" + base.partition("【本轮禁忌】")[2]
            audit = {"l2_id": c["id"], "l2_status": "random_forced", "activation_reason": "random",
                     "misconception_evidence": "", "readiness": "", "l2_kind": ""}
        else:
            instr, audit = _refine(base, l2_pool, dlg, context, self.models, self.ablate)
        sel2 = audit["l2_id"]
        audit["base_instruction"] = base
        audit["base_input_sha256"] = hashlib.sha256((system + "\n" + user).encode()).hexdigest()
        audit["l2_pool_size"] = len(l2_pool)

        self.log.append({
            "pos": pos,
            "turn_stu": n_stu,
            "est_stage": obs.get("estimated_stage", ""),
            "primary_friction": obs.get("primary_friction", ""),
            "l1_id": sel1,
            "l2_id": sel2,
            "reason": str(j.get("reason") or ""),
            "instruction": instr,
            **audit,
        })
        if not instr:
            return ""
        return f"【教学经验，这一轮优先照着做】{instr}"


# ---- Shared trajectory inspection helpers for A_evol and A_gate ----
def done_brief(v):
    dm = v.get("done") or {}
    if not dm:
        return "unknown"
    return ", ".join(f"{e}:{s or 'unfin'}" for e, s in sorted(dm.items()))


def failure_mode_of(v):
    dm = v.get("done") or {}
    vals = list(dm.values())
    if (not v.get("finished")) or any(x is None for x in vals):
        return "stalled_unfin"
    if any(x in ("told_m", "told_c") for x in vals):
        return "early_tell"
    return "shallow_or_relapse"


def visible_phase_bucket(v, prev_day=None):
    pos = v.get("pos", 1)
    if pos == 1:
        return "first"
    dt = (v.get("day", 0) - prev_day) if prev_day is not None else 0.0
    if dt <= 3:
        return "short_revisit"
    if dt <= 25:
        return "mid_revisit"
    return "long_revisit"


def collect_tutored_cases(run_dir, source_arm="A0"):
    """Collect ONLY genuinely tutored visits (rounds >= 1; strictly excludes 0-round solved_alone visits)."""
    run_dir = Path(run_dir)
    by_phase = collections.defaultdict(list)
    all_cases = []
    source_trajs = []
    for p in sorted(run_dir.glob("v7*.json")):
        d = json.loads(p.read_text())
        if source_arm not in (d.get("arms") or {}):
            continue
        source_trajs.append(d["traj_id"])
        arm_d = d["arms"][source_arm]
        trs = arm_d.get("transcripts") or {}
        prev_day = None
        for v in arm_d["visits"]:
            ph = visible_phase_bucket(v, prev_day)
            dt = (v.get("day", 0) - prev_day) if prev_day is not None else 0.0
            prev_day = v.get("day", 0)
            rounds = int(v.get("rounds", 0))
            tr = trs.get(str(v["pos"])) or []
            if rounds < 1 or len(tr) < 2:
                continue
            item = {
                "traj_id": d["traj_id"],
                "pos": v["pos"],
                "phase": ph,
                "dt": dt,
                "lo": float(v["outcome"]),
                "fmode": failure_mode_of(v),
                "done": done_brief(v),
                "finished": bool(v.get("finished")),
                "rounds": rounds,
                "q": str(v.get("question_text") or tr[0])[:140],
                "tr": tr,
            }
            by_phase[ph].append(item)
            all_cases.append(item)
    return by_phase, all_cases, sorted(set(source_trajs))
