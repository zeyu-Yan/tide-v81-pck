"""TIDE v8: Agent 2 (ExperienceEvolverAgent) & Agent 3 (ChampionChallengerGateAgent).

Minimal Champion-Challenger 4-Agent Evolution:
  - Agent 2 (A_evol):
      * bootstrap_seed(b1_dir)               -> Cold-start Challenger L̃_1 from genuine tutored A0 visits (rounds>=1)
      * propose_challenger(champ, run_dir)   -> Just 2 global LLM calls (1 for L1, 1 for L2) over residual Champion
                                                failures, adaptively emitting 0..N atomic mutations:
                                                  - ADD    : fill uncovered <stage, friction> or L2-NONE misconception gap
                                                  - SPLIT  : narrow bimodal parent to winning niche + spawn mutually
                                                             exclusive new-mechanism child for failing subgroup
                                                  - REVISE : mechanism-locked local repair for weak card
                                                (returns [] when converged -> natural saturation!)
  - Agent 3 (A_gate):
      * Single unified Champion-vs-Challenger falsification & atomic commit/rollback rule on unseen training students:
          Delta(m) = E_student[ Y(Challenger) - Y(Champion) ] on visits where mutation m was activated.
          Require student support, LO gain and bounded unfinished-rate regression.
"""
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

from env7 import config as CFG
from method import schema as SC

from . import pck_lib_v8 as PK8

LearnerObserverAgent = PK8.VisibleObserverV8
PedagogicalComposerAgent = PK8.TIDEV8Method


def _boot(xs, n_boot=1000, seed=0):
    arr = np.asarray(xs, dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    ms = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


def _fmt_case(c, tag):
    tr = "\n".join("    " + l[:150].replace("\n", " ") for l in (c.get("tr") or [])[:8])
    return (
        f"  [{tag}] 第{c['pos']}课(距上次{c['dt']:.0f}天) | 延迟LO={c['lo']:.1f} | 模式={c['fmode']} | "
        f"完成={c['done']} | 轮数={c['rounds']}\n"
        f"    题目：{c['q'][:120]}\n"
        f"    对话：\n{tr}"
    )


def _sample_diverse_contrast(clist, n_low=5, n_high=4):
    """Sample BOTH stalled_unfin and early_tell low-LO failures + diverse genuine-tutored high-LO wins."""
    ordered = sorted(clist, key=lambda x: x["lo"])
    stalled = [c for c in ordered if c["fmode"] == "stalled_unfin"]
    early = [c for c in ordered if c["fmode"] == "early_tell"]
    other = [c for c in ordered if c["fmode"] not in ("stalled_unfin", "early_tell")]

    lows, seen = [], set()
    for bucket, quota in ((stalled, n_low // 2), (early, n_low - n_low // 2), (other, 2), (ordered, n_low)):
        cnt = 0
        for c in bucket:
            k = (c["traj_id"], c["pos"])
            if k in seen:
                continue
            lows.append(c)
            seen.add(k)
            cnt += 1
            if cnt >= quota or len(lows) >= n_low:
                break
        if len(lows) >= n_low:
            break

    highs, used_t = [], set()
    for c in reversed(ordered):
        if len(highs) >= n_high:
            break
        k = (c["traj_id"], c["pos"])
        if k in seen:
            continue
        if c["traj_id"] in used_t and len(ordered) > n_high * 3:
            continue
        highs.append(c)
        seen.add(k)
        used_t.add(c["traj_id"])
    return lows, highs


# ---- Prompts for Agent 2 (A_evol): Seed Bootstrap + Global Adaptive Evolution ----
L1_SEED_SYS_V8 = (
    "你是教学经验提炼智能体（Experience Evolver — L1 跨领域交互策略层 PK）。\n"
    "你会看到一批**真实发生师生辅导（≥1轮）**的课堂对话，分为：\n"
    "  - 【低保持失败课】：既有“早讲遗忘（early_tell）”案例，也有“反复空问导致卡死未做完（stalled_unfin）”案例；\n"
    "  - 【高保持成功课】：学生真正内化、7天/30天后仍能独立保持的成功辅导对话。\n"
    "请提炼**生态位与教学机制彼此互斥**的 L1 策略卡，严格遵守以下铁律：\n"
    "1. **结构化生态位（按 阶段 × 学生可见摩擦 充分分化）**：每张卡必须写清 `stage_scope`（从 first|new_or_transfer|consolidate|review|relearn 中选1-2个）、"
    "`friction_signal`（具体可见学生互动摩擦，如自我否定退缩 / 伸手要答案 / 漏看错读条件 / 固执坚持错误直觉 / 机械背套口诀 / 凭字眼乱猜 / 发散跑偏 / 节奏偏慢）与唯一 `mechanism`；\n"
    "   请为当前阶段暴露出的**每一种不同学生互动摩擦各提炼 1 张独立策略卡**（确保不同学生、不同阶段都有专属应对卡，不要把多种摩擦合并成一张粗卡）；\n"
    "2. **零剧透 + 当轮落回原题（双底线）**：\n"
    "   - 绝不能替学生点破本题具体步骤、报出旧方法名/公式或写出算式（避免变成直接讲法 `early_tell`）；\n"
    "   - 任何情绪承接、回忆线索或低门槛支架都必须**当轮直接落回当前原题，请学生自己说出思路或算出原题这一步**（绝不能只问脱离原题的是非判断题，避免卡死 `stalled_unfin`）；\n"
    "3. **绝对纯度**：L1 严禁出现任何阿拉伯数字或中文具体数字，也严禁出现任何数学题型/运算名词（竖式、部分积、数位、位值、份数、一倍量、基准量、倍数、括号、分配律、进位、除数、乘数、余数等）。\n"
    '严格只输出 JSON：{"cards":[{"title":"8-14字标题","stage_scope":"...","mechanism":"简短英文机制标识",'
    '"friction_signal":"15-36字具体可见摩擦","action":"28-48字单一核心动作(必落回原题)","anti_pattern":"18-36字反事实禁忌"}]}'
)

L2_SEED_SYS_V8 = (
    "你是学科教学法知识提炼智能体（Experience Evolver — L2 跨题库数学认知诊断层 PCK）。\n"
    "在双层架构中，交互姿态、情绪安抚与阶段节奏由 L1（PK）全权负责；你的唯一任务是从真实师生对话中提炼**与 L1 严格正交的跨题库数学认知诊断卡（Label-Free PCK）**。\n"
    "【铁律】\n"
    "1. **零数字零标签**：严禁出现任何阿拉伯数字、具体中文例题数字（如“十七”“十二”“除以二”等）或数据集技能目录名，只用抽象数量关系表达；\n"
    "2. **零 L1 流程套话**：严禁出现“先安抚/先回忆/不要给答案/多鼓励”等通用流程语；\n"
    "3. 以 invariant 描述适用结构与数学关系，涵盖实际错误、具体步骤障碍或迁移困难。diagnostic_probe 只给可改写的原题小提示。核对运算方向、表示及所求关系，不能把特殊数字或特例推广成普遍规律。\n"
    '严格只输出 JSON：{"cards":[{"title":"6-12字纯数学认知原型名","cluster":"简短英文原型标识",'
    '"misconception_signal":"具体障碍及适用结构","diagnostic_probe":"可改写的原题单步提示","invariant":"12-28字被忽略的核心数学不变量"}]}'
)

L1_EVOLVE_SYS_V8 = (
    "你是教学经验自适应演化智能体（Experience Evolver — L1 跨领域交互策略层 PK）。\n"
    "你会看到：\n"
    "  1. 当前冠军经验库中全部活跃 L1 卡片及其在未见训练学生上的实证表现（支持学生数 n、平均 LO、获胜课数 n+、失败课数 n-）；\n"
    "  2. 本批刚被证伪淘汰的卡片摘要（帮助识别空出来的覆盖盲区）；\n"
    "  3. 当前冠军库仍然出现低延迟保持或未完成的**残余失败对话案例**（含对应主导 L1 卡与病因模式）。\n"
    "请你严格按系统分配的任务产出原子变异（任务的类型与修复对象已由代码按实证证据确定，你只负责具体内容生成）：\n"
    "【三类原子变异算子】\n"
    "  - `REVISE`（存量修复，任务 A 标记为 REVISE 的卡）：该卡机制已覆盖该教学情境但执行失败，请**锁定原 `mechanism` 与 `stage_scope` 不可漂移**，针对失败案例的病因做局部微修。\n"
    "    **可执行性铁律**：改写后的 `action` 必须包含三要素——① **具体教学微步**（学生当轮在原题上做什么可见动作，如'圈出''逐项读出''写出一小步'，禁止'尝试思考''仔细看看'类空话）；② **完成判断**（如何确认这一微步已完成，以什么为凭据进入下一步）；③ **持续卡顿支架调整**（若学生该微步仍卡住，下一步如何降梯：给思路抓手还是极简半步示范）。\n"
    "  - `SPLIT`（存量分化，任务 A 标记为 SPLIT 的卡）：该卡呈现双峰分化（在获胜生态位大胜、在失败子群反复失败），**不要把它改写成平庸万能卡**！将父卡 `narrowed_parent` 收窄到其获胜生态位（保持原 `mechanism` 与 `stage_scope`），同时针对失败子群裂变出 1 张拥有**互斥新 `mechanism`** 的专精卡 `new_child`。\n"
    "    **SPLIT 子卡特化分支铁律**：子卡是父卡的**局部特化分支**，不参与全局竞争——`stage_scope` 必须写**具体阶段**（严禁 `any`），`friction_signal` 必须与父卡及全库所有卡的触发情境**互斥**（只接住父卡搞不定的那类失败子群，父卡能接好的情境绝不多抢）。\n"
    "  禁止把任务A的 REVISE/SPLIT 偷换成 ADD！\n"
    "  - `ADD`（新经验发现，任务 B）：系统已指定未覆盖的失败案例。仅当这些案例暴露出**现有活跃 L1 完全未覆盖的学生可见互动摩擦或阶段盲区**时，为每种独立摩擦新增 1 张互斥新机制卡；\n"
    "    **生态位区分原则**：与阶段强绑定的策略（初学起步、巩固/复习零剧透唤回、长间隔重建）写具体 `stage_scope`；而跨阶段稳定出现的学生摩擦（如漏看错读核对原文、发散跑偏收束、伸手依赖交权、固执反例检验）应设为 `stage_scope=\"any\"`，避免被锁死在单一阶段饿死！\n"
    "  【机制互斥】新增卡的 `mechanism` 必须与库中所有现有卡不同（代码会拒绝重复机制，重复即丢弃该变异）。\n"
    "【绝对红线】\n"
    "  1. 强势好卡（失败极少且高分）**绝对不要动**；\n"
    "  2. 所有产出的 L1 卡片必须同时守住双底线：① **零剧透**（绝不替学生点破本题具体步骤、报出旧方法名/公式或写出算式）；② **当轮落回原题推进**（严禁只问脱离原题的是非判断题）；"
    "且**严禁包含任何阿拉伯/中文具体数字或数学题型名词**（竖式、部分积、数位、位值、份数、一倍量、基准量、倍数、括号、分配律、进位、除数、乘数、余数）。\n"
    '严格只输出一个 JSON 对象：{"mutations":[\n'
    '  {"op":"REVISE","target_id":"任务A中标记REVISE的卡","reason":"一句话单因诊断（引用失败案例病因）","revised_card":{"title":"...","stage_scope":"保持原值","mechanism":"保持原机制","friction_signal":"...","action":"...","anti_pattern":"..."}},\n'
    '  {"op":"SPLIT","target_id":"任务A中标记SPLIT的卡","reason":"一句话双峰分化诊断","narrowed_parent":{"title":"...","stage_scope":"保持获胜生态位","mechanism":"保持原机制","friction_signal":"...","action":"...","anti_pattern":"..."},"new_child":{"title":"...","stage_scope":"具体单阶段(禁any)","mechanism":"互斥新机制","friction_signal":"与父卡及全库互斥的失败子群触发","action":"...","anti_pattern":"..."}},\n'
    '  {"op":"ADD","reason":"一句话缺口诊断（引用未覆盖案例）","card":{"title":"...","stage_scope":"...","mechanism":"...","friction_signal":"...","action":"...","anti_pattern":"..."}}\n'
    ']}'
)

L2_EVOLVE_SYS_V8 = (
    "你是学科教学法自适应演化智能体（Experience Evolver — L2 跨题库数学认知诊断层 PCK）。\n"
    "你会看到：\n"
    "  1. 当前冠军经验库中全部活跃 L2 数学诊断卡及其实证表现；\n"
    "  2. 两类残余失败案例：① 命中了某张 L2 卡但仍未破冰的案例（任务 A，用于 `REVISE` 存量修复）；② 整节课未命中任何 L2 卡（`l2_id=NONE`）却暴露数学错觉的未覆盖案例（任务 B，用于 `ADD`）。\n"
    "请你严格按系统分配的两类任务产出原子变异（任务的类型与修复对象已由代码按实证证据确定，你只负责具体内容生成）：\n"
    "  - `REVISE`（存量修复，任务 A 标记为 REVISE 的卡）：该卡错觉信号已命中这些对话但诊断失败，请保持原 `cluster` 不可漂移，纠正不变量与适用前提，将示例改成保持学生表示和目标的原题单步提示（必须落在当前原题的具体对象上，禁止抽象空问），并按失败案例病因收紧 `misconception_signal` 的适用结构前提（防误触发）。\n"
    "  - `SPLIT`（存量分化，任务 A 标记为 SPLIT 的卡）：该卡双峰分化时，父卡 `narrowed_parent` 收窄到获胜生态位（保持原 `cluster`），裂变出 1 张**互斥新 `cluster`** 的子卡 `new_child`。子卡 `misconception_signal` 必须写清适用的具体数学结构前提，且与父卡及全库所有 L2 卡的错觉信号**互斥**（只接父卡接不住的失败子群）。\n"
    "  禁止把任务A的 REVISE/SPLIT 偷换成 ADD！\n"
    "  - `ADD`（新经验发现，任务 B）：系统已指定未命中 L2 的失败案例。只要其中真实暴露出**现有活跃 L2 未覆盖的具体知识障碍**（例如运算顺序/同级结合错觉、试商余数与商位占位错觉、低位满十进位未更新高位、提取公共因子漏项、凑整补差方向弄反等），**每发现 1 种清晰的新知识障碍就新增 1 张对应诊断卡**（若确实已被现有 L2 覆盖或无具体知识障碍，则不新增）；\n"
    "  错误、明确的步骤困难、迁移受阻都可作为证据。先写明关系与结构，提示只作示例。不得把个别写法或数值当作一般规律。\n  【原型互斥】新增卡的 `cluster` 必须与库中所有现有卡不同（代码会拒绝重复原型，重复即丢弃该变异）。\n"
    "【绝对红线】\n"
    "  1. **零数字零标签**：严禁出现任何阿拉伯数字或具体中文例题数字（如“十七”“十二”“除以二”“乘三”等），严禁数据集技能目录名；\n"
    "  2. **零 L1 流程套话**：严禁混入安抚、回忆旧法、不给答案等 L1 通用流程语；\n"
    "  3. 强势高分 L2 卡不要乱改。\n"
    '严格只输出一个 JSON 对象：{"mutations":[\n'
    '  {"op":"REVISE","target_id":"任务A中标记REVISE的卡","reason":"一句话诊断（引用失败案例病因）","revised_card":{"title":"...","cluster":"保持原值","misconception_signal":"...","diagnostic_probe":"...","invariant":"..."}},\n'
    '  {"op":"SPLIT","target_id":"任务A中标记SPLIT的卡","reason":"一句话双峰分化诊断","narrowed_parent":{"title":"...","cluster":"保持原值","misconception_signal":"...","diagnostic_probe":"...","invariant":"..."},"new_child":{"title":"...","cluster":"互斥新原型","misconception_signal":"...","diagnostic_probe":"...","invariant":"..."}},\n'
    '  {"op":"ADD","reason":"...","card":{"title":"...","cluster":"...","misconception_signal":"...","diagnostic_probe":"...","invariant":"..."}}\n'
    ']}'
)


def _sanitized_seed_cards(sys_prompt, user_prompt, layer, models, max_tokens=3600):
    raw = CFG.chat("method", sys_prompt, user_prompt, max_tokens=max_tokens, temperature=0.0, models=models) or ""
    cards = PK8.parse_json(raw).get("cards") or []
    # Keep already-pure cards; ONLY ask LLM to sanitize the impure ones so good cards are never lost on retry!
    pure = [c for c in cards if PK8.is_card_pure(c, layer)]
    impure = [c for c in cards if isinstance(c, dict) and not PK8.is_card_pure(c, layer)]
    if impure:
        bad_terms = sorted({t for c in impure for t in (PK8.find_l1_math_terms(c) if layer == "strategy" else [])})
        fix = (
            f"\n\n【仅改写以下 {len(impure)} 张不合规卡片的措辞，保留原机制不变】\n"
            f"{json.dumps({'cards': impure}, ensure_ascii=False, indent=1)}\n"
            "问题：混入了具体数字（阿拉伯/中文具体例数）"
            + (f"或 L1 禁止的数学题型名词（{bad_terms}）" if bad_terms else "")
            + "。请只把这些禁用词替换为跨领域通用教学语言（如用“当前步骤/关键关系/已知条件/方法步骤”替代具体数学术语），原样输出改写后的 JSON："
        )
        raw2 = CFG.chat("method", sys_prompt, fix, max_tokens=max_tokens, temperature=0.0, models=models) or ""
        for c2 in (PK8.parse_json(raw2).get("cards") or []):
            if PK8.is_card_pure(c2, layer):
                pure.append(c2)
    return pure


def _sanitized_mutations(sys_prompt, user_prompt, layer, models, max_tokens=3600):
    raw = CFG.chat("method", sys_prompt, user_prompt, max_tokens=max_tokens, temperature=0.0, models=models) or ""
    muts = PK8.parse_json(raw).get("mutations") or []

    def _mut_pure(m):
        if not isinstance(m, dict):
            return False
        op = str(m.get("op") or "").upper()
        if op == "ADD":
            return PK8.is_card_pure(m.get("card"), layer)
        if op == "REVISE":
            return PK8.is_card_pure(m.get("revised_card"), layer)
        if op == "SPLIT":
            return PK8.is_card_pure(m.get("narrowed_parent"), layer) and PK8.is_card_pure(m.get("new_child"), layer)
        return False

    pure = [m for m in muts if _mut_pure(m)]
    impure = [m for m in muts if isinstance(m, dict) and not _mut_pure(m)]
    if impure:
        fix = (
            f"\n\n【仅净化以下 {len(impure)} 条不合规变异中的具体数字或禁用数学词，保持原 op 与机制不变】\n"
            f"{json.dumps({'mutations': impure}, ensure_ascii=False, indent=1)}\n"
            "请彻底删除所有具体数字（含中文具体数字如十七/十二/除以二）"
            + ("以及 L1 禁止的数学题型名词（用“当前步骤/关键关系/已知条件”等通用教学词替代）" if layer == "strategy" else "")
            + "，只输出净化后的 mutations JSON："
        )
        raw2 = CFG.chat("method", sys_prompt, fix, max_tokens=max_tokens, temperature=0.0, models=models) or ""
        for m2 in (PK8.parse_json(raw2).get("mutations") or []):
            if _mut_pure(m2):
                pure.append(m2)
    return pure


def _dominant_l1_and_l2_by_pos(arm_d):
    """Per-visit dominant L1 card (highest turn count, earliest tie-break) + set of fired L2 cards."""
    l1_cnt = collections.defaultdict(collections.Counter)
    l1_ord = collections.defaultdict(list)
    l2_set = collections.defaultdict(set)
    for e in (arm_d.get("log") or []):
        pos = e.get("pos")
        c1, c2 = e.get("l1_id"), e.get("l2_id")
        if c1 and c1 != "NONE":
            l1_cnt[pos][c1] += 1
            l1_ord[pos].append(c1)
        if c2 and c2 != "NONE":
            l2_set[pos].add(c2)
    dom_l1 = {}
    for pos, cnt in l1_cnt.items():
        mx = max(cnt.values())
        for cid in l1_ord[pos]:
            if cnt[cid] == mx:
                dom_l1[pos] = cid
                break
    return dom_l1, l2_set


class ExperienceEvolverAgent:
    """Agent 2 (A_evol): Cold-start seed bootstrap (B1) + Global 2-call adaptive Champion evolution (B2/B3)."""

    def __init__(self, models=None):
        self.models = models

    def bootstrap_seed(self, run_dir, source_arm="A0", safety_cap_l1_per_phase=5, safety_cap_l2=12):
        """Batch 1: Adaptive zero-probe cold-start Challenger L̃_1 from genuine tutored A0 visits (rounds >= 1)."""
        proposer_model = (self.models or CFG.DEFAULT_MODELS)["method"]
        by_phase, all_cases, source_trajs = PK8.collect_tutored_cases(run_dir, source_arm=source_arm)
        cards = []
        l1_num, l2_num = 1, 1

        phase_meta = [
            ("first", "first", "初次学习新内容（第1课：覆盖畏难退缩、伸手依赖、盲目猜数、粗心漏条件等不同学生反应）"),
            ("short_revisit", "new_or_transfer,consolidate", "短期连续学习（新题迁移与短期巩固：覆盖巩固期主动提取、迁移期辨析适用条件、防机械套口诀、收束跑偏）"),
            ("mid_revisit", "review", "中期回访复习（隔4-25天：覆盖模糊旧知零剧透唤回、固执错念自证反例、漏看条件核对）"),
            ("long_revisit", "relearn", "长间隔重学（隔25天以上：覆盖断档低门槛重建入口、旧错复发回题核验）"),
        ]
        seen_mechs = set()
        brief_l1 = []
        for ph, default_scope, desc in phase_meta:
            clist = by_phase.get(ph) or []
            if len(clist) < 4:
                continue
            lows, highs = _sample_diverse_contrast(clist, n_low=8, n_high=5)
            avoid = f"\n此前阶段已提炼过的 L1 机制（请提炼本阶段尚未覆盖的新生态位或新学生摩擦，严禁重复）：{brief_l1}\n" if brief_l1 else ""
            blob = (
                "【低保持失败课（含卡死未完成 stalled_unfin 与早讲遗忘 early_tell）】：\n"
                + "\n".join(_fmt_case(c, f"低分{i+1}") for i, c in enumerate(lows))
                + "\n\n【高保持成功辅导课（均有真实老师辅导）】：\n"
                + "\n".join(_fmt_case(c, f"高分{i+1}") for i, c in enumerate(highs))
            )
            user = (
                f"当前可见阶段：{ph}（推荐 stage_scope={default_scope}；{desc}）{avoid}\n\n{blob}\n\n"
                "请针对上述对话中真实出现的**每一种不同学生互动摩擦与阶段需求**，自适应提炼对应的 L1 策略卡（通常每个阶段覆盖 2–4 种不同摩擦，绝不把不同摩擦混成一张粗卡；零剧透、必落回原题推进；零数字零数学题型词），严格输出 JSON："
            )
            raw_cards = _sanitized_seed_cards(L1_SEED_SYS_V8, user, "strategy", self.models)
            for rc in raw_cards[:safety_cap_l1_per_phase]:
                if not rc.get("stage_scope"):
                    rc["stage_scope"] = default_scope
                norm = PK8.normalize_v8_card(rc, f"L1_{l1_num:03d}", "strategy", proposer_model, source_trajs, born_batch=1, cluster_fallback=default_scope)
                if norm and norm["mechanism"] not in seen_mechs:
                    cards.append(norm)
                    seen_mechs.add(norm["mechanism"])
                    brief_l1.append(f"{norm['title']}({norm['stage_scope']}|{norm['mechanism']})")
                    l1_num += 1

        lows_all, highs_all = _sample_diverse_contrast(all_cases, n_low=14, n_high=6)
        blob_l2 = (
            "【低保持典型数学错因辅导课】：\n"
            + "\n".join(_fmt_case(c, f"错因{i+1}") for i, c in enumerate(lows_all))
            + "\n\n【高保持有效数学破冰辅导课】：\n"
            + "\n".join(_fmt_case(c, f"破冰{i+1}") for i, c in enumerate(highs_all))
        )
        user_l2 = (
            "下面是跨多类数学题目的真实师生辅导对话（已过滤 0 轮独立作答，零标签、零具体数字）。\n\n"
            f"{blob_l2}\n\n"
            "请自适应提炼互不重复的跨题库数学认知诊断（L2）种子卡（只使用有明确错误、具体步骤困难或迁移障碍证据的原型），严格输出 JSON："
        )
        raw_l2 = _sanitized_seed_cards(L2_SEED_SYS_V8, user_l2, "pck", self.models)
        seen_l2_t, seen_l2_cl = set(), set()
        for rc in raw_l2[:safety_cap_l2]:
            norm = PK8.normalize_v8_card(rc, f"L2_{l2_num:03d}", "pck", proposer_model, source_trajs, born_batch=1, cluster_fallback=f"arch_{l2_num}")
            if norm and norm["title"] not in seen_l2_t and norm["cluster"] not in seen_l2_cl:
                cards.append(norm)
                seen_l2_t.add(norm["title"])
                seen_l2_cl.add(norm["cluster"])
                l2_num += 1

        return SC.Library(
            cards=cards,
            meta={
                "env_version": "v8.1",
                "role": "challenger_b1",
                "proposer_model": proposer_model,
                "n_l1": sum(1 for c in cards if c["layer"] == "strategy"),
                "n_l2": sum(1 for c in cards if c["layer"] == "pck"),
                "source_traj_ids": source_trajs,
            },
        )

    def propose_challenger(self, champion_lib, verify_dir, diag_arm="CHALL", ref_arm="CHAMP", born_batch=2, safety_cap_per_layer=5):
        """Global 2-call adaptive evolution (1 call L1, 1 call L2) from current Champion's residual failures.

        Returns `(challenger_lib, pending_mutations)`. If `pending_mutations` is empty, the library has converged!
        """
        proposer_model = (self.models or CFG.DEFAULT_MODELS)["method"]
        verify_dir = Path(verify_dir)
        data = [json.loads(p.read_text()) for p in sorted(verify_dir.glob("v7*.json"))]
        if not data:
            return champion_lib.clone(), []

        # Collect per-card observable win / stalled-unfinished / low-retention stats & residual failure cases
        card_wins = collections.Counter()
        card_fails = collections.Counter()
        card_unfin = collections.Counter()
        card_low_ret = collections.Counter()
        card_total = collections.Counter()
        card_los = collections.defaultdict(list)
        card_diffs = collections.defaultdict(list)
        l1_fail_pool = []
        l2_none_fail_pool = []
        l2_hit_fail_pool = []
        src_trajs = []

        for d in data:
            arms = d.get("arms") or {}
            if diag_arm not in arms:
                continue
            src_trajs.append(d["traj_id"])
            ad = arms[diag_arm]
            rd = arms.get(ref_arm)
            r_by_pos = {v["pos"]: v for v in rd["visits"]} if rd else {}
            trs = ad.get("transcripts") or {}
            dom_l1, l2_set = _dominant_l1_and_l2_by_pos(ad)

            prev_day = None
            for v in ad["visits"]:
                ph = PK8.visible_phase_bucket(v, prev_day)
                dt = (v.get("day", 0) - prev_day) if prev_day is not None else 0.0
                prev_day = v.get("day", 0)
                rounds = int(v.get("rounds", 0))
                tr = trs.get(str(v["pos"])) or []
                if rounds < 1 or len(tr) < 2:
                    continue
                pos = v["pos"]
                lo = float(v["outcome"])
                r_lo = float(r_by_pos[pos]["outcome"]) if pos in r_by_pos else lo
                diff = lo - r_lo
                c1 = dom_l1.get(pos, "NONE")
                c2s = sorted(l2_set.get(pos) or set())

                is_unfin = not bool(v.get("finished"))
                is_fail = is_unfin or lo <= 40.0 or (rd is not None and diff <= -5.0)
                is_win = (not is_unfin) and (lo >= 60.0 or (rd is not None and diff >= 6.0))

                for cid in ([c1] if c1 != "NONE" else []) + c2s:
                    card_total[cid] += 1
                    card_los[cid].append(lo)
                    card_diffs[cid].append(diff)
                    if is_unfin:
                        card_unfin[cid] += 1
                    elif is_fail:
                        card_low_ret[cid] += 1
                    if is_fail:
                        card_fails[cid] += 1
                    elif is_win:
                        card_wins[cid] += 1

                if is_fail:
                    selected = [e for e in ad.get("log") or [] if e.get("pos") == pos and e.get("l1_id") == c1]
                    latest = selected[-1] if selected else {}
                    item = {
                        "traj_id": d["traj_id"],
                        "pos": pos,
                        "phase": latest.get("est_stage") or ("first" if pos == 1 else "unknown"),
                        "gap_bucket": ph,
                        "friction": latest.get("primary_friction") or "",
                        "dt": dt,
                        "lo": lo,
                        "diff": diff,
                        "fmode": PK8.failure_mode_of(v),
                        "done": PK8.done_brief(v),
                        "rounds": rounds,
                        "dom_l1": c1,
                        "l2s": c2s,
                        "q": str(v.get("question_text") or tr[0])[:140],
                        "tr": tr,
                    }
                    l1_fail_pool.append(item)
                    if not c2s:
                        l2_none_fail_pool.append(item)
                    else:
                        l2_hit_fail_pool.append(item)

        def _pick(pool, k=12):
            # Spread selection across distinct students AND distinct question openings so Evolver sees all recurring gap clusters!
            pool = sorted(pool, key=lambda x: (0 if x["fmode"] == "stalled_unfin" else 1, x["lo"], x["diff"]))
            out_p, seen_t, seen_q = [], set(), set()
            for x in pool:
                q_key = (x.get("q") or "")[:18]
                if (x["traj_id"] in seen_t or q_key in seen_q) and len(pool) > k * 2:
                    continue
                out_p.append(x)
                seen_t.add(x["traj_id"])
                seen_q.add(q_key)
                if len(out_p) >= k:
                    break
            if len(out_p) < k:
                picked_keys = {(x["traj_id"], x["pos"]) for x in out_p}
                for x in pool:
                    if (x["traj_id"], x["pos"]) not in picked_keys:
                        out_p.append(x)
                        if len(out_p) >= k:
                            break
            return out_p

        chall = champion_lib.clone()
        active_l1 = [c for c in chall.cards if c["layer"] == "strategy" and c.get("status") in ("accepted", "validating")]
        inactive_l1 = [c for c in chall.cards if c["layer"] == "strategy" and c.get("status") == "inactive"]
        active_l2 = [c for c in chall.cards if c["layer"] == "pck" and c.get("status") in ("accepted", "validating")]

        # ---- Code-level candidate classification: REPAIR (REVISE) vs DISCOVERY (ADD) ----
        # L1 is force-selected by the composer, so card selection alone does NOT prove the
        # situation was covered: a card is a REVISE target only when its niche
        # (stage_scope x trigger) actually covers the failing case AND the card repeatedly
        # fails there (stalled_unfin or high unfin rate). Otherwise the case belongs to ADD.
        L1_FRICTION_WORDS = (
            "退缩", "畏难", "依赖", "伸手", "要答案", "要步骤", "读题", "看错", "漏看", "看反", "抄错",
            "猜", "固执", "坚持", "口诀", "公式", "套", "发散", "跑偏", "慢", "节奏",
        )

        def _niche_covers(card, item):
            scope = str(card.get("stage_scope") or "any")
            if scope != "any" and item["phase"] not in [s.strip() for s in scope.split(",") if s.strip()]:
                return False
            trig = str(card.get("trigger") or "")
            friction = item.get("friction", "")
            if not friction:  # legacy logs without Observer fields
                return item.get("fmode") == "stalled_unfin"
            return any(w in trig and w in friction for w in L1_FRICTION_WORDS) or any(
                friction[i:i+2] in trig for i in range(len(friction)-1))

        def _build_repair_queue(cards, fail_pool, unfin_cnt, total_cnt, id_key, wins_cnt=None, fails_cnt=None):
            """Group failures by the active card whose niche covers them; rank candidates by failing students.

            Each candidate is tagged with a code-determined suggested op: SPLIT when the card is
            clearly bimodal (wins>=3 AND fails>=3: the mechanism itself only fits half the niche),
            otherwise REVISE (mechanism right, execution weak)."""

            by_card = collections.defaultdict(lambda: collections.defaultdict(set))
            eligible = {c["id"]: c for c in cards if c.get("status") == "accepted"}
            for x in fail_pool:
                raw = x.get(id_key)
                for cid in sorted(set(raw if isinstance(raw, list) else [raw]) - {None, "NONE"}):
                    card = eligible.get(cid)
                    if not card:
                        continue
                    if id_key == "dom_l1" and not _niche_covers(card, x):
                        continue
                    rate = unfin_cnt[cid] / max(1, total_cnt[cid])
                    if (x["fmode"] == "stalled_unfin" or rate >= 0.25 or
                            x["diff"] <= -5 or x["lo"] <= 40):
                        by_card[cid][x["traj_id"]].add((x["traj_id"], x["pos"]))
            cands = []
            for cid, stu in by_card.items():
                n_stu = len(stu)
                cases = [c for s in stu.values() for c in s]
                bimodal = bool(wins_cnt and fails_cnt and wins_cnt[cid] >= 3 and fails_cnt[cid] >= 3)
                cands.append({"card_id": cid, "n_fail_stu": n_stu, "case_keys": cases, "suggested_op": "SPLIT" if bimodal else "REVISE"})
            cands.sort(key=lambda x: -x["n_fail_stu"])
            return cands

        l1_repair_cands = _build_repair_queue(active_l1, l1_fail_pool, card_unfin, card_total, "dom_l1", card_wins, card_fails)
        l2_repair_cands = _build_repair_queue(active_l2, l2_hit_fail_pool, card_unfin, card_total, "l2s", card_wins, card_fails)

        # Uncovered L1 failures (niche of dominant card does not cover -> ADD candidates)
        l1_add_pool = [
            x for x in l1_fail_pool
            if not any(_niche_covers(c, x) for c in active_l1)
        ]

        next_l1 = max([int(c["id"].split("_")[1]) for c in chall.cards if c["id"].startswith("L1_")] or [0]) + 1
        next_l2 = max([int(c["id"].split("_")[1]) for c in chall.cards if c["id"].startswith("L2_")] or [0]) + 1
        by_id = {c["id"]: c for c in chall.cards}
        pending_mutations = []
        mut_idx = 1

        # ---- Call 1: Global L1 Adaptive Evolution (code-assigned REVISE repairs + budgeted ADD discoveries) ----
        if len(l1_fail_pool) >= 3:
            l1_summary = []
            for c in active_l1:
                cid = c["id"]
                ev = c.get("evidence") or {}
                mlo = round(float(np.mean(card_los[cid])), 1) if card_los[cid] else ev.get("mean_lo")
                l1_summary.append(
                    f"- [{cid} v{c.get('version',1)} {c.get('status')}] {c['title']} "
                    f"(阶段={c.get('stage_scope')}, 机制={c.get('mechanism')}, n={ev.get('support_students')}, "
                    f"dRef={ev.get('delta_vs_ref')}, 本批课数={card_total[cid]}, LO={mlo}, "
                    f"胜={card_wins[cid]}, 未完={card_unfin[cid]}, 低保持={card_low_ret[cid]})\n"
                    f"    摩擦:{c['trigger']} | 做法:{c['action']} | 禁忌:{c['anti_pattern']}"
                )
            dropped_l1 = ", ".join(f"{c['title']}({c.get('stage_scope')}|{c.get('mechanism')})" for c in inactive_l1) or "无"

            # ---- Task A: assigned REVISE targets (code-determined, ranked by failing students) ----
            by_id_l1 = {c["id"]: c for c in active_l1}
            taskA_lines = []
            for cand in l1_repair_cands[:safety_cap_per_layer]:
                cid = cand["card_id"]
                card = by_id_l1.get(cid)
                if card is None:
                    continue
                n = card_total[cid]
                uf = card_unfin[cid]
                prev_ev = card.get("evidence") or {}
                prev_note = ""
                if card.get("status") == "validating" and prev_ev.get("support_students"):
                    prev_note = f"（跨批累积证据: 前批n={prev_ev['support_students']}, Δ_LO={prev_ev.get('delta_vs_ref')}, Δ_unfin={prev_ev.get('delta_unfin_vs_ref')}——本批继续积累，若同向再转正）"
                cases = [x for x in l1_fail_pool if (x["traj_id"], x["pos"]) in cand["case_keys"] and x["fmode"] == "stalled_unfin"][:3]
                case_txt = "\n".join(_fmt_case(x, f"{cid}-失败{j+1}") for j, x in enumerate(cases)) or "（无 stalled_unfin 样本，参考低保持失败案例）"
                if not cases:
                    case_txt = "\n".join(_fmt_case(x, f"{cid}-失败{j+1}") for j, x in enumerate([x for x in l1_fail_pool if (x["traj_id"], x["pos"]) in cand["case_keys"]][:3])) or "（本批无该卡关联失败案例，仅按历史统计微修）"
                sug = cand.get("suggested_op", "REVISE")
                taskA_lines.append(
                    f"待修卡 [{cid}] {card['title']} (阶段={card.get('stage_scope')}, 机制={card.get('mechanism')}, "
                    f"本批课数={n}, 未完={uf} ({100.0*uf/max(1,n):.0f}%), 胜={card_wins[cid]}, 低保持={card_low_ret[cid]}) "
                    f"→ 系统指定操作: {sug}" + ("（双峰分化：收窄父卡到获胜生态位 + 裂变互斥新机制子卡）" if sug == "SPLIT" else "")
                    + (prev_note if card["layer"] == "strategy" else "")
                    + f"\n  当前做法:{card['action']} | 禁忌:{card['anti_pattern']}\n{case_txt}"
                )
            taskA1 = "\n\n".join(taskA_lines) if taskA_lines else "（本批无达到修复阈值的存量卡，跳过任务A，不要自选卡片 REVISE）"

            # ---- Task B: ADD candidates (uncovered failures, budget shrinks as repairs grow) ----
            add_budget = max(0, safety_cap_per_layer - len(taskA_lines))
            sample_add = _pick(l1_add_pool, k=12)
            blob_add = "\n".join(_fmt_case(x, f"未覆盖失败{i+1}(主L1={x['dom_l1']})") for i, x in enumerate(sample_add)) or "（无）"

            user1 = (
                f"当前冠军库活跃 L1 卡片（共 {len(active_l1)} 张）：\n" + ("\n".join(l1_summary) or "（空）")
                + f"\n本批淘汰/失活 L1 卡片（可供检查是否存在覆盖盲区）：{dropped_l1}"
                + f"\n\n【任务A · 存量修复（按指定 REVISE 或 SPLIT，缺乏结构分化证据时可跳过）】：\n{taskA1}"
                + f"\n\n【任务B · 新经验发现 ADD（至多 {add_budget} 条；仅当失败案例暴露现有卡完全未覆盖的摩擦缺口时提议）】：\n本批未被覆盖的失败案例（共 {len(l1_add_pool)} 课，多样化抽样 {len(sample_add)} 课）：\n{blob_add}\n\n"
                "严格按任务A/任务B的指定对象与预算输出变异（禁止将任务A的REVISE偷换成ADD，禁止自选任务A之外的卡做REVISE）；若两类均无对象则输出 {\"mutations\":[]}。严格输出 JSON："
            )
            raw_m1 = _sanitized_mutations(L1_EVOLVE_SYS_V8, user1, "strategy", self.models)
            seen_mechs = {c.get("mechanism") for c in active_l1 if c.get("mechanism")}
            assigned_l1_cands = l1_repair_cands[:safety_cap_per_layer]
            assigned_l1_targets = {c["card_id"] for c in assigned_l1_cands}
            assigned_l1_ops = {c["card_id"]: c.get("suggested_op", "REVISE") for c in assigned_l1_cands}
            add_cnt1 = 0
            touched_targets = set()
            for m in raw_m1[:safety_cap_per_layer * 2]:
                op = str(m.get("op") or "").upper()
                reason = str(m.get("reason") or "").strip()
                if op == "ADD":
                    if add_cnt1 >= add_budget:
                        continue  # ADD budget exhausted -> silently drop extra ADDs
                    cid = f"L1_{next_l1:03d}"
                    nc = PK8.normalize_v8_card(m["card"], cid, "strategy", proposer_model, sorted(set(src_trajs)), version=1, born_batch=born_batch)
                    if nc and nc["mechanism"] not in seen_mechs:
                        chall.cards.append(nc)
                        by_id[cid] = nc
                        seen_mechs.add(nc["mechanism"])
                        pending_mutations.append({"mut_id": f"M{mut_idx}", "op": "ADD", "layer": "strategy", "card_ids": [cid], "reason": reason})
                        mut_idx += 1
                        next_l1 += 1
                        add_cnt1 += 1
                elif op == "REVISE":
                    tid = str(m.get("target_id") or "").strip()
                    old = by_id.get(tid)
                    # Hard assignment: only code-assigned REVISE targets may be REVISEd (anti-smuggling;
                    # bimodal cards are SPLIT-assigned and must not be silently REVISEd instead)
                    if not old or old["layer"] != "strategy" or tid in touched_targets or assigned_l1_ops.get(tid) != "REVISE":
                        continue
                    rc_raw = dict(m["revised_card"])
                    # Hard mechanism lock: REVISE cannot drift card's pedagogical mechanism!
                    rc_raw["mechanism"] = old.get("mechanism")
                    nc = PK8.normalize_v8_card(rc_raw, tid, "strategy", proposer_model, sorted(set(src_trajs)), version=int(old.get("version", 1)) + 1, born_batch=old.get("born_batch", 1))
                    if nc:
                        # carry accumulated validating evidence onto the new candidate (same parent lineage)
                        prev_ev = old.get("evidence") or {}
                        if old.get("status") == "validating" and prev_ev.get("support_students"):
                            nc["status"] = "validating"
                            nc["evidence"] = dict(prev_ev)
                        parent_snap = json.loads(json.dumps(old))
                        idx = chall.cards.index(old)
                        chall.cards[idx] = nc
                        by_id[tid] = nc
                        touched_targets.add(tid)
                        pending_mutations.append({
                            "mut_id": f"M{mut_idx}", "op": "REVISE", "layer": "strategy",
                            "target_id": tid, "card_ids": [tid], "parent_snapshot": parent_snap, "reason": reason,
                        })
                        mut_idx += 1
                elif op == "SPLIT":
                    tid = str(m.get("target_id") or "").strip()
                    old_card = by_id.get(tid)
                    # Hard assignment: only code-assigned bimodal repair targets may be SPLIT (anti-smuggling)
                    sug = assigned_l1_ops.get(tid)
                    if not old_card or old_card["layer"] != "strategy" or tid in touched_targets or sug != "SPLIT":
                        continue
                    p_raw = dict(m.get("narrowed_parent") or {})
                    p_raw["mechanism"] = old_card.get("mechanism")  # parent keeps original mechanism
                    c_raw = dict(m.get("new_child") or {})
                    cid = f"L1_{next_l1:03d}"
                    np_card = PK8.normalize_v8_card(p_raw, tid, "strategy", proposer_model, sorted(set(src_trajs)), version=int(old_card.get("version", 1)) + 1, born_batch=old_card.get("born_batch", 1))
                    nc_card = PK8.normalize_v8_card(c_raw, cid, "strategy", proposer_model, sorted(set(src_trajs)), version=1, born_batch=born_batch)
                    # SPLIT child must be a local specialization: concrete stage_scope required (no 'any')
                    child_scope_ok = nc_card and str(nc_card.get("stage_scope") or "").strip() not in ("", "any")
                    if child_scope_ok and np_card and nc_card and nc_card["mechanism"] not in seen_mechs:
                        parent_snap = json.loads(json.dumps(old_card))
                        idx = chall.cards.index(old_card)
                        chall.cards[idx] = np_card
                        chall.cards.append(nc_card)
                        by_id[tid] = np_card
                        by_id[cid] = nc_card
                        seen_mechs.add(nc_card["mechanism"])
                        touched_targets.add(tid)
                        pending_mutations.append({
                            "mut_id": f"M{mut_idx}", "op": "SPLIT", "layer": "strategy",
                            "target_id": tid, "child_id": cid, "card_ids": [tid, cid],
                            "parent_snapshot": parent_snap, "reason": reason,
                        })
                        mut_idx += 1
                        next_l1 += 1

        # ---- Call 2: Global L2 Adaptive Evolution (REVISE from L2-hit failures + ADD from L2=NONE) ----
        if l2_none_fail_pool or l2_repair_cands:
            l2_summary = []
            for c in active_l2:
                cid = c["id"]
                ev = c.get("evidence") or {}
                mlo = round(float(np.mean(card_los[cid])), 1) if card_los[cid] else ev.get("mean_lo")
                l2_summary.append(
                    f"- [{cid} v{c.get('version',1)} {c.get('status')}] {c['title']} "
                    f"(原型={c.get('cluster')}, n={ev.get('support_students')}, dRef={ev.get('delta_vs_ref')}, "
                    f"本批课数={card_total[cid]}, LO={mlo}, 胜={card_wins[cid]}, 未完={card_unfin[cid]}, 低保持={card_low_ret[cid]})\n"
                    f"    错觉:{c['trigger']} | 诊断问:{c['action']} | 不变量:{c['anti_pattern']}"
                )
            s_none = _pick(l2_none_fail_pool, k=12)
            # ---- Task A: assigned L2 REVISE targets (code-determined) ----
            by_id_l2 = {c["id"]: c for c in active_l2}
            taskA2_lines = []
            for cand in l2_repair_cands[:safety_cap_per_layer]:
                cid = cand["card_id"]
                card = by_id_l2.get(cid)
                if card is None:
                    continue
                n = card_total[cid]
                cases = [x for x in l2_hit_fail_pool if (x["traj_id"], x["pos"]) in cand["case_keys"]][:3]
                case_txt = "\n".join(_fmt_case(x, f"{cid}-失败{j+1}") for j, x in enumerate(cases)) or "（本批无该卡关联失败案例，仅按历史统计微修）"
                sug = cand.get("suggested_op", "REVISE")
                taskA2_lines.append(
                    f"待修卡 [{cid}] {card['title']} (原型={card.get('cluster')}, 本批课数={n}, "
                    f"未完={card_unfin[cid]}, 胜={card_wins[cid]}, 低保持={card_low_ret[cid]}) "
                    f"→ 系统指定操作: {sug}" + ("（双峰分化：收窄父卡 + 裂变互斥新原型子卡）" if sug == "SPLIT" else "")
                    + f"\n  错觉:{card['trigger']} | 诊断问:{card['action']} | 不变量:{card['anti_pattern']}\n{case_txt}"
                )
            taskA2 = "\n\n".join(taskA2_lines) if taskA2_lines else "（本批无达到修复阈值的存量 L2 卡，跳过任务A，不要自选卡片 REVISE）"
            blob2 = (
                f"【任务A · 存量修复（按指定 REVISE 或 SPLIT，缺乏结构分化证据时可跳过）】：\n{taskA2}"
                + f"\n\n【任务B · 新经验发现 ADD】：未命中任何 L2 卡（l2_id=NONE）的失败案例（共 {len(l2_none_fail_pool)} 课，多样化抽样 {len(s_none)} 课）：\n"
                + ("\n".join(_fmt_case(x, f"无L2-{i+1}") for i, x in enumerate(s_none)) or "（无）")
            )
            user2 = (
                f"当前冠军库活跃 L2 数学诊断卡（共 {len(active_l2)} 张）：\n" + ("\n".join(l2_summary) or "（空）")
                + f"\n\n{blob2}\n\n"
                "严格按任务A/任务B的指定对象输出变异（禁止将任务A的REVISE偷换成ADD，禁止自选任务A之外的卡做REVISE）；若两类均无对象则输出 {\"mutations\":[]}。严格输出 JSON："
            )
            raw_m2 = _sanitized_mutations(L2_EVOLVE_SYS_V8, user2, "pck", self.models)
            assigned_l2_cands = l2_repair_cands[:safety_cap_per_layer]
            assigned_l2_ops = {c["card_id"]: c.get("suggested_op", "REVISE") for c in assigned_l2_cands}
            seen_clusters = {c.get("cluster") for c in active_l2 if c.get("cluster")}
            seen_titles2 = {c.get("title") for c in chall.cards if c["layer"] == "pck"}
            add_budget2 = max(0, safety_cap_per_layer - len(taskA2_lines)) if s_none else 0
            add_cnt2 = 0
            touched_l2 = set()
            for m in raw_m2[:safety_cap_per_layer * 2]:
                op = str(m.get("op") or "").upper()
                reason = str(m.get("reason") or "").strip()
                if op == "ADD":
                    if add_cnt2 >= add_budget2:
                        continue  # ADD budget exhausted
                    cid = f"L2_{next_l2:03d}"
                    nc = PK8.normalize_v8_card(m["card"], cid, "pck", proposer_model, sorted(set(src_trajs)), version=1, born_batch=born_batch, cluster_fallback=f"arch_{next_l2}")
                    if nc and nc["cluster"] not in seen_clusters and nc["title"] not in seen_titles2:
                        chall.cards.append(nc)
                        by_id[cid] = nc
                        seen_clusters.add(nc["cluster"])
                        seen_titles2.add(nc["title"])
                        pending_mutations.append({"mut_id": f"M{mut_idx}", "op": "ADD", "layer": "pck", "card_ids": [cid], "reason": reason})
                        mut_idx += 1
                        next_l2 += 1
                        add_cnt2 += 1
                elif op == "REVISE":
                    tid = str(m.get("target_id") or "").strip()
                    old = by_id.get(tid)
                    # Hard assignment: only code-assigned REVISE targets may be REVISEd (anti-smuggling)
                    if not old or old["layer"] != "pck" or tid in touched_l2 or assigned_l2_ops.get(tid) != "REVISE":
                        continue
                    rc_raw = dict(m["revised_card"])
                    rc_raw["cluster"] = old.get("cluster")
                    nc = PK8.normalize_v8_card(rc_raw, tid, "pck", proposer_model, sorted(set(src_trajs)), version=int(old.get("version", 1)) + 1, born_batch=old.get("born_batch", 1))
                    if nc:
                        parent_snap = json.loads(json.dumps(old))
                        idx = chall.cards.index(old)
                        chall.cards[idx] = nc
                        by_id[tid] = nc
                        touched_l2.add(tid)
                        pending_mutations.append({
                            "mut_id": f"M{mut_idx}", "op": "REVISE", "layer": "pck",
                            "target_id": tid, "card_ids": [tid], "parent_snapshot": parent_snap, "reason": reason,
                        })
                        mut_idx += 1
                elif op == "SPLIT":
                    tid = str(m.get("target_id") or "").strip()
                    old_card = by_id.get(tid)
                    # Hard assignment: only code-assigned bimodal repair targets may be SPLIT
                    if not old_card or old_card["layer"] != "pck" or tid in touched_l2 or assigned_l2_ops.get(tid) != "SPLIT":
                        continue
                    p_raw = dict(m.get("narrowed_parent") or {})
                    p_raw["cluster"] = old_card.get("cluster")
                    c_raw = dict(m.get("new_child") or {})
                    cid = f"L2_{next_l2:03d}"
                    np_card = PK8.normalize_v8_card(p_raw, tid, "pck", proposer_model, sorted(set(src_trajs)), version=int(old_card.get("version", 1)) + 1, born_batch=old_card.get("born_batch", 1))
                    nc_card = PK8.normalize_v8_card(c_raw, cid, "pck", proposer_model, sorted(set(src_trajs)), version=1, born_batch=born_batch, cluster_fallback=f"arch_{next_l2}")
                    if np_card and nc_card and nc_card["cluster"] not in seen_clusters and nc_card["title"] not in seen_titles2:
                        parent_snap = json.loads(json.dumps(old_card))
                        idx = chall.cards.index(old_card)
                        chall.cards[idx] = np_card
                        chall.cards.append(nc_card)
                        by_id[tid] = np_card
                        by_id[cid] = nc_card
                        seen_clusters.add(nc_card["cluster"])
                        seen_titles2.add(nc_card["title"])
                        touched_l2.add(tid)
                        pending_mutations.append({
                            "mut_id": f"M{mut_idx}", "op": "SPLIT", "layer": "pck",
                            "target_id": tid, "child_id": cid, "card_ids": [tid, cid],
                            "parent_snapshot": parent_snap, "reason": reason,
                        })
                        mut_idx += 1
                        next_l2 += 1

        # Ensure every card carried into Challenger from Champion is cleanly tracked:
        # if no mutations were proposed, pending_mutations == [] signals natural convergence.
        # In Champion, only `accepted` cards run (deploy_proposed=False), so Challenger cleanly tests
        # {accepted Champion cards + validating specialist cards + new pending_mutations} vs Champion!
        chall.meta["role"] = f"challenger_b{born_batch}"
        chall.meta["repair_queue"] = {"L1": [c["card_id"] for c in l1_repair_cands],
                                       "L2": [c["card_id"] for c in l2_repair_cands]}
        chall.meta["pending_mutations"] = pending_mutations
        chall.meta["n_l1"] = sum(1 for c in chall.cards if c["layer"] == "strategy" and c["status"] != "inactive")
        chall.meta["n_l2"] = sum(1 for c in chall.cards if c["layer"] == "pck" and c["status"] != "inactive")
        return chall, pending_mutations


def _paired_cases(directory, treatment, reference):
    """A visit counts once per mutation, including when both split cards fire."""
    cases, overall = {}, []
    for path in sorted(Path(directory).glob("v7*.json")):
        doc = json.loads(path.read_text(encoding="utf8"))
        arms = doc.get("arms", {})
        if treatment not in arms or reference not in arms:
            continue
        cand, ref = arms[treatment], arms[reference]
        sid = str(doc.get("uid") if doc.get("uid") is not None else doc["traj_id"])
        overall.append(float(cand["lo"]) - float(ref["lo"]))
        baseline = {v["pos"]: v for v in ref["visits"]}
        dom, pck = _dominant_l1_and_l2_by_pos(cand)
        for v in cand["visits"]:
            pos = v["pos"]
            if not v.get("rounds") or pos not in baseline:
                continue
            other = baseline[pos]
            credit = set(pck.get(pos, []))
            if pos in dom:
                credit.add(dom[pos])
            lo = float(v["outcome"])
            key = (sid, str(doc["traj_id"]) + "/" + str(pos))
            cases[key] = (credit, [lo - float(other["outcome"]),
                                   int(bool(other["finished"])) - int(bool(v["finished"])), lo])
    if not overall:
        raise ValueError(f"No paired trajectories for {treatment} and {reference} in {directory}")
    return cases, overall


def _version_key(card):
    fields = ("id", "version", "layer", "cluster", "stage_scope", "trigger",
              "action", "anti_pattern", "invariant", "diagnostic_probe", "mechanism",
              "misconception_signal", "friction_signal", "title")
    return hashlib.sha256(json.dumps({k: card.get(k) for k in fields}, sort_keys=True).encode()).hexdigest()


def _evidence(cases, cards, reference, reference_key, previous=None):
    token = [_version_key(card) for card in cards]
    ids = {card["id"] for card in cards}
    prev = previous or {}
    records = {}
    if prev.get("candidate_key") == token and prev.get("reference_key") == reference_key:
        records = json.loads(json.dumps(prev.get("pairs", {})))
    for (sid, key), (credit, value) in cases.items():
        if credit & ids:
            records.setdefault(sid, {})[key] = value
    means = [np.mean(list(values.values()), axis=0) for values in records.values() if values]
    result = dict(reference_arm=reference, reference_key=reference_key, candidate_key=token,
                  support_students=len(means), support_visits=sum(map(len, records.values())),
                  delta_vs_ref=None, delta_unfin_vs_ref=None, mean_lo=None, ci95=None, pairs=records)
    if means:
        delta, low, high = _boot([v[0] for v in means])
        result.update(delta_vs_ref=delta, delta_unfin_vs_ref=float(np.mean([v[1] for v in means])),
                      mean_lo=float(np.mean([v[2] for v in means])), ci95=[low, high])
    return result


def _decision(ev, required, min_delta, tolerance):
    if ev["support_students"] < max(1, required):
        return "validating"
    if ev["delta_vs_ref"] > min_delta and ev["delta_unfin_vs_ref"] <= tolerance:
        return "accepted"
    return "inactive"


def _store(card, ev, status):
    card["status"] = status
    card["evidence"] = {k: v for k, v in ev.items() if k != "pairs" or status == "validating"}


class ChampionChallengerGateAgent:
    """LO-first dual gate. Only pending additions pool data across identical references."""

    def select_bootstrap_champion(self, seed_lib, verify_dir, chall_arm="CHALL", ref_arm="A0",
                                  min_support_l1=3, min_support_l2=2, min_delta=0., unfin_tol=0.03):
        cases, _ = _paired_cases(verify_dir, chall_arm, ref_arm)
        champ = seed_lib.clone()
        for card in champ.cards:
            pck = card["layer"] == "pck"
            ev = _evidence(cases, [card], ref_arm, "seed:" + ref_arm)
            status = _decision(ev, min_support_l2 if pck else min_support_l1, min_delta, unfin_tol)
            if not pck and not ev["support_students"]:
                status = "inactive"
            _store(card, ev, status)
        counts = dict(collections.Counter(c["status"] for c in champ.cards))
        champ.meta.update(role="champion_1", gate_ref=ref_arm)
        self._counts(champ)
        return champ, counts

    @staticmethod
    def _counts(champ):
        for label, layer in (("l1", "strategy"), ("l2", "pck")):
            champ.meta["n_accepted_" + label] = sum(
                c["status"] == "accepted" and c["layer"] == layer for c in champ.cards)
        champ.meta["n_active_total"] = sum(c["status"] in ("accepted", "validating") for c in champ.cards)

    def judge_challenger(self, champion_lib, challenger_lib, verify_dir, champ_arm="CHAMP",
                         chall_arm="CHALL", min_support_l1=3, min_support_l2=2, min_delta=0.,
                         unfin_tol=0.03, revise_lo_floor=None):
        # The legacy floor argument is accepted for old launchers. It cannot authorize LO losses.
        cases, overall = _paired_cases(verify_dir, chall_arm, champ_arm)
        result = challenger_lib.clone()
        idx = {c["id"]: i for i, c in enumerate(result.cards)}
        ref_key = champ_arm + ":" + hashlib.sha256(json.dumps(
            [_version_key(c) for c in champion_lib.cards if c["status"] == "accepted"]).encode()).hexdigest()
        committed, rolled, audit = [], [], []
        touched = set()
        for m in result.meta.pop("pending_mutations", []):
            ids, op = m["card_ids"], m["op"]
            touched.update(ids)
            cards = [result.cards[idx[cid]] for cid in ids]
            req = min_support_l2 if m["layer"] == "pck" else min_support_l1
            ev = _evidence(cases, cards, champ_arm, ref_key)
            status = _decision(ev, req, min_delta, unfin_tol)
            rec = dict(mut_id=m["mut_id"], op=op, card_ids=ids, n_stu=ev["support_students"],
                       delta_vs_champ=ev["delta_vs_ref"], delta_unfin=ev["delta_unfin_vs_ref"])
            if status == "accepted":
                for card in cards:
                    _store(card, ev, status)
                committed.append(rec)
                decision = "COMMIT"
            elif op == "ADD" and status == "validating" and m["layer"] == "pck":
                _store(cards[0], ev, status)
                decision = "VALIDATING"
            else:
                # Underpowered edits cannot displace a committed parent.
                for card in cards:
                    if op != "ADD" and card["id"] == m["target_id"]:
                        result.cards[idx[card["id"]]] = json.loads(json.dumps(m["parent_snapshot"]))
                    else:
                        _store(card, ev, "inactive")
                rolled.append(rec)
                decision = "ROLLBACK"
            reason = ("insufficient_support" if status == "validating" else
                      "lo_below_margin" if ev["delta_vs_ref"] <= min_delta else
                      "unfin_regression" if status == "inactive" else "passed")
            audit.append(dict(rec, decision=decision, reason=reason, req_n=req, criterion="lo_and_completion",
                              coverage=round(rec["n_stu"]/len(overall), 4), support_visits=ev["support_visits"],
                              delta_lo=ev["delta_vs_ref"]))

        for card in result.cards:
            if card["id"] in touched or card["status"] != "validating":
                continue
            req = min_support_l2 if card["layer"] == "pck" else min_support_l1
            if not any(card["id"] in credits for credits, _ in cases.values()):
                continue
            ev = _evidence(cases, [card], champ_arm, ref_key, card.get("evidence"))
            status = _decision(ev, req, min_delta, unfin_tol)
            _store(card, ev, status)
            audit.append(dict(op="CARRY", card_ids=[card["id"]], n_stu=ev["support_students"],
                              decision=status.upper(), delta_lo=ev["delta_vs_ref"],
                              delta_unfin=ev["delta_unfin_vs_ref"]))
        result.meta.update(overall_chall_vs_champ=float(np.mean(overall)), committed_mutations=committed,
                           rolled_back_mutations=rolled, mutation_audit=audit)
        self._counts(result)
        return result, committed, rolled
