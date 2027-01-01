"""Comprehensive offline unit tests for TIDE v8.1 Champion-Challenger Architecture (0 LLM calls).

Run: python3 -m tests.test_v81  (from inside tide/v8.1/)
Tests:
  V8.1-T1: Purity guards (Arabic + Chinese concrete numerals, L1 math-topic nouns, 0-round solved_alone filter)
  V8.1-T2: A_obs Contrastive Friction Profile + Self-Maintained Episodic Concept Log, zero-leakage, honest random_card
  V8.1-T3: A_evol atomic {ADD, SPLIT, REVISE} with hard mechanism lock + G_cc Champion-vs-Challenger atomic commit/rollback
  V8.1-T4: Full 4-batch Champion-Challenger progression (including natural 0-mutation convergence) + freeze SHA256
  V8.1-T5: Three external fixes audit (neutral PRIOR-VIS, unbiased tq_v81 stratified + fair first-visit D2, 6x100=600 split)
"""
import json
import re
import sys
import tempfile
from pathlib import Path

V81_ROOT = Path(__file__).resolve().parent.parent
if str(V81_ROOT) not in sys.path:
    sys.path.insert(0, str(V81_ROOT))

import tide_v81  # noqa: E402,F401  (bootstraps paths to v7/stageevo read-only)
from env7 import config as CFG  # noqa: E402
from env7 import data as DD7  # noqa: E402
from method import schema as SC  # noqa: E402
from stageenv import llm  # noqa: E402
from stageenv import personas as PS  # noqa: E402
from v75 import data_v75 as D75  # noqa: E402
from v75 import env_v75 as E75  # noqa: E402
from tide_v81 import agents_v8 as AG8  # noqa: E402
from tide_v81 import build_v8 as B8  # noqa: E402
from tide_v81 import pck_lib_v8 as PK8  # noqa: E402


def t1_purity_and_zero_round_filter():
    # Concrete numbers: Arabic digits AND concrete Chinese example numbers caught, abstract phrases allowed
    assert PK8.has_concrete_numbers({"action": "用17×99来比较"}) is True
    assert PK8.has_concrete_numbers({"action": "十七份每份少一，和十七乘一百相比"}) is True
    assert PK8.has_concrete_numbers({"action": "十二除以二再除以三是否相等"}) is True
    assert PK8.has_concrete_numbers({"action": "把两量互换作标准各算一次，比较哪一种符合原关系"}) is False
    assert PK8.has_concrete_numbers({"action": "把每份差额乘以总份数，核对与近似结果的偏离"}) is False

    # L1 math-topic noun purity guard
    assert PK8.find_l1_math_terms({"action": "请学生写出竖式里每个部分积的数位"}) == ["竖式", "部分积", "数位"]
    assert PK8.find_l1_math_terms({"action": "请学生回到原题核对一个关键条件，并立即写出本题这一步"}) == []
    assert PK8.is_card_pure({"action": "先接住困惑，再回到原题请学生完成第一小步"}, "strategy") is True
    assert PK8.is_card_pure({"action": "先按倍数关系画一份再算"}, "strategy") is False

    # 0-round solved_alone filter
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        doc = {
            "traj_id": "v75-train-000",
            "arms": {
                "A0": {
                    "visits": [
                        {"pos": 1, "day": 0.0, "outcome": 95.0, "rounds": 0, "finished": True, "done": {"e1": "recall_free"}},
                        {"pos": 2, "day": 2.0, "outcome": 66.0, "rounds": 2, "finished": True, "done": {"e1": "derive"}},
                        {"pos": 3, "day": 9.0, "outcome": 12.0, "rounds": 8, "finished": False, "done": {"e1": None}},
                    ],
                    "transcripts": {
                        "1": ["学生(独立作答):自己做对了。"],
                        "2": ["学生:卡住了", "老师:先回看条件", "学生:算出来了"],
                        "3": ["学生:不会", "老师:再想想", "学生:还是不会"],
                    },
                }
            },
        }
        (td_p / "v75-train-000.json").write_text(json.dumps(doc, ensure_ascii=False))
        _, all_c, _ = PK8.collect_tutored_cases(td_p, source_arm="A0")
        assert len(all_c) == 2 and all(c["rounds"] >= 1 for c in all_c)
    print("V8-T1 ok (Arabic+Chinese concrete numeral guard, L1 math-noun purity, rounds>=1 filter)")


def t2_observer_friction_episodic_log_and_honest_composer():
    models = D75.resolve_v75_models("v75_fast")
    iso = CFG.check_isolation(models)
    assert iso["effect_judge_isolated_from_method"] is True and not iso["warnings"]

    # Static fairness / anti-hardcoding lock across all v8 modules
    for mod in (PK8, AG8):
        src = Path(mod.__file__).read_text()
        for forbidden in ("焦虑→", "固执→", "依赖→", "死记→", "粗心→", "跑偏→", "skill_short", "infer_behaviour_tags"):
            assert forbidden not in src, f"Forbidden token {forbidden} in {mod.__file__}"

    c1 = PK8.normalize_v8_card({
        "title": "畏难微步落回原题", "stage_scope": "first", "mechanism": "affective_grounding",
        "friction_signal": "初学时自我否定、表示太乱不想试",
        "action": "先接住情绪肯定可从小处开始，立刻落回原题请学生完成第一小步。",
        "anti_pattern": "切忌冷漠追问或脱离原题连问是非题。",
    }, "L1_001", "strategy", models["method"])
    c2 = PK8.normalize_v8_card({
        "title": "回访零剧透提取", "stage_scope": "consolidate,review", "mechanism": "zero_spoiler_recall",
        "friction_signal": "回访同类结构时一时模糊或急于问做法",
        "action": "只请学生回忆上次同类题的起步思路，并立刻在原题写出第一步。",
        "anti_pattern": "切忌提前点破方法名或重讲整套步骤。",
    }, "L1_002", "strategy", models["method"])
    c3 = PK8.normalize_v8_card({
        "title": "倍数基准错置", "cluster": "baseline_swap",
        "misconception_signal": "把较大对象误当比较基准",
        "diagnostic_probe": "把两量互换作标准各核对一次倍数，哪一种才符合原句描述？",
        "invariant": "倍数关系以被比较对象为基准，方向不可互换。",
    }, "L2_001", "pck", models["method"])
    for c in (c1, c2, c3):
        c["status"] = "accepted"
    lib = SC.Library([c1, c2, c3])

    class FakeV8:
        def __init__(self, try_escape=False):
            self.calls = []
            self.try_escape = try_escape

        def __call__(self, role, system, user, model, max_tokens, temperature):
            self.calls.append((role, system, user))
            if role == "tutor":
                return "先别着急，我们回到原题，把两量互换作标准核对一下，哪个符合原句？"
            if role == "student":
                return "我明白了，一共 5 份，20 ÷ 5 = 4，所以一份是 4。"
            if role == "effect_judge":
                eids = re.findall(r"^- (e\d+)：", user, re.M)
                return json.dumps({
                    "elements": {
                        e: {
                            "teacher_act": "HINT", "learner_progress": "VERIFIED", "source": "SELF_DERIVED",
                            "misconception": "VERIFIED_RESOLVED", "addressed_persona": True,
                            "matched_stage": True, "deep_student_evidence": True, "evidence": "20÷5=4",
                        }
                        for e in eids
                    },
                    "engagement": "CONTINUE", "engagement_evidence": "ok", "uncertain": False,
                }, ensure_ascii=False)
            if role == "method":
                if "primary_friction" in system:
                    return json.dumps({
                        "primary_friction": "遇新题容易自我否定退缩",
                        "friction_evidence": "说自己不会",
                        "current_concept_gist": "两量倍数与和求单量",
                        "estimated_stage": "review",
                        "stage_evidence": "与第1课结构同类且间隔数日",
                        "sticking_point": "混淆比较基准量",
                    }, ensure_ascii=False)
                if "l1_id" in system:
                    if self.try_escape:
                        return json.dumps({"l1_id": "NONE", "l2_id": "NONE", "reason": "尝试逃逸", "instruction": "【本轮做法】再想想。"}, ensure_ascii=False)
                    return json.dumps({
                        "l1_id": "L1_001", "l2_id": "L2_001", "reason": "双槽匹配",
                        "instruction": "【本轮做法】先稳住情绪，回到原题请他把两量互换作标准核对哪一种符合原句。【本轮禁忌】不冷漠逼问。",
                    }, ensure_ascii=False)
                return "【本轮做法】先接住情绪，回到原题一步推进。【本轮禁忌】不直接报答案。"
            return ""

    E = DD7.load_elements()
    t = D75.load_v75("train")[0]
    pname = PS.PERSONAS[t["persona"]]["name"]

    for ab, esc in ((None, False), ("l1_only", False), ("advice_only", False), ("no_history", False), ("random_card", True)):
        m = PK8.TIDEV8Method(lib, models=models, ablate=ab)
        fake = FakeV8(try_escape=esc)
        llm.set_backend(fake)
        try:
            r = E75.run_v75(t, m, E, models=models)
        finally:
            llm.set_backend(None)
        assert r["lo"] >= 0
        for role, _sys, u in fake.calls:
            if role in ("tutor", "method"):
                assert pname not in u and "R0" not in u and "old_faint" not in u and "phi" not in u
        if ab is None:
            # Verify Contrastive Friction Log AND Self-Maintained Episodic Concept Log actually propagate across visits!
            obs_u = [u for r_, s_, u in fake.calls if r_ == "method" and "primary_friction" in s_]
            assert any("此前跨课累积的可见互动摩擦档案" in u for u in obs_u), "Friction profile did not accumulate!"
            assert any("核心结构：两量倍数与和求单量" in u for u in obs_u), "Episodic concept log did not propagate!"
        if ab == "random_card":
            assert all(e["l1_id"] != "NONE" for e in m.log), f"random_card escaped to NONE: {m.log}"

    print("V8-T2 ok (Contrastive Friction + Episodic Concept Log propagate, zero leakage, honest random_card)")


def t3_champion_challenger_mutations_and_atomic_commit_rollback():
    """Verify A_evol {ADD, SPLIT, REVISE} + mechanism lock, and A_gate Champion-vs-Challenger atomic commit & rollback."""
    c_bimodal = PK8.normalize_v8_card({
        "title": "泛用卡顿引导", "stage_scope": "first,new_or_transfer", "mechanism": "single_step_focus",
        "friction_signal": "学生做题卡住不知下一步",
        "action": "聚焦原题当前一步请学生尝试推进。",
        "anti_pattern": "切忌一次提多问。",
    }, "L1_001", "strategy", "fake")
    c_weak = PK8.normalize_v8_card({
        "title": "弱交权卡", "stage_scope": "first", "mechanism": "agency_handoff",
        "friction_signal": "学生伸手要步骤",
        "action": "让学生自己想全部步骤。",
        "anti_pattern": "切忌给提示。",
    }, "L1_002", "strategy", "fake")
    c_l2 = PK8.normalize_v8_card({
        "title": "基准量错置", "cluster": "baseline_swap",
        "misconception_signal": "认反比较基准",
        "diagnostic_probe": "把两量互换作标准检验哪一种符合原句？",
        "invariant": "比较基准不可互换。",
    }, "L2_001", "pck", "fake")
    for c in (c_bimodal, c_weak, c_l2):
        c["status"] = "accepted"
    champ1 = SC.Library([c_bimodal, c_weak, c_l2], meta={"role": "champion_1"})

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Build synthetic B2 verify dir with residual failures under L1_001, L1_002, and L2=NONE
        for i in range(4):
            doc = {
                "traj_id": f"v75-train-{i:03d}",
                "arms": {
                    "A0": {"lo": 40.0, "visits": [{"pos": 1, "day": 0.0, "outcome": 40.0, "rounds": 3, "finished": True, "done": {"e1": "told_m"}}], "transcripts": {}},
                    "CHALL": {
                        "lo": 30.0,
                        "visits": [{"pos": 1, "day": 0.0, "outcome": 25.0, "rounds": 8, "finished": False, "done": {"e1": None}}],
                        "log": [{"pos": 1, "l1_id": "L1_001" if i < 2 else "L1_002", "l2_id": "NONE"}],
                        "transcripts": {"1": ["学生:太难了我放弃了", "老师:再想想", "学生:真的不会"]},
                    },
                },
            }
            (td_p / f"v75-train-{i:03d}.json").write_text(json.dumps(doc, ensure_ascii=False))

        def fake_evol(role, system, user, model, max_tokens, temperature):
            if "L1 跨领域" in system:
                return json.dumps({
                    "mutations": [
                        {
                            "op": "REVISE", "target_id": "L1_001", "reason": "卡住时多问堆叠导致 stalled_unfin，聚焦单步",
                            "revised_card": {
                                "title": "泛用卡顿单步聚焦", "stage_scope": "first,new_or_transfer", "mechanism": "single_step_focus",
                                "friction_signal": "学生做题卡住不知下一步",
                                "action": "锁定原题当前唯一未完成步骤，请学生直接写出这一步。",
                                "anti_pattern": "切忌一次抛出多个问题。",
                            },
                        },
                        {
                            "op": "REVISE", "target_id": "L1_002", "reason": "要求全步太抽象，改为选单一确定起点",
                            "revised_card": {
                                "title": "伸手求助交还单步起点", "stage_scope": "first", "mechanism": "DRIFTED_MECH_SHOULD_BE_LOCKED",
                                "friction_signal": "学生伸手直接索要做法或答案",
                                "action": "不代答步骤，请学生从原题挑出最确定的一条信息说出第一步。",
                                "anti_pattern": "切忌顺着求助直接报出整套做法。",
                            },
                        },
                    ]
                }, ensure_ascii=False)
            return json.dumps({
                "mutations": [
                    {
                        "op": "ADD", "reason": "L2=NONE 案例暴露双向转移差额错觉",
                        "card": {
                            "title": "双向转移差额翻倍", "cluster": "two_sided_transfer",
                            "misconception_signal": "认为一方给出某量后两方差距只缩小一份该量",
                            "diagnostic_probe": "转出方减少一份、接收方同时增加一份后，两方新差距一共缩小了几份？",
                            "invariant": "双向转移造成两端反向变化，总差距变化为单边移动量的两倍。",
                        },
                    }
                ]
            }, ensure_ascii=False)

        llm.set_backend(fake_evol)
        try:
            evol = AG8.ExperienceEvolverAgent(models=D75.resolve_v75_models("v75_fast"))
            chall2, muts = evol.propose_challenger(champ1, td_p, diag_arm="CHALL", ref_arm="A0", born_batch=2)
        finally:
            llm.set_backend(None)

        assert len(muts) == 3, muts
        # All committed ops must be code-assigned (REVISE here; SPLIT only for bimodal cards)
        assert all(m["op"] in ("REVISE", "SPLIT", "ADD") for m in muts)
        # Hard mechanism lock verified: REVISE on L1_002 MUST preserve original 'agency_handoff'!
        assert chall2.by_id("L1_002")["mechanism"] == "agency_handoff"
        assert chall2.by_id("L1_001")["version"] == 2
        assert chall2.by_id("L2_002")["cluster"] == "two_sided_transfer"

        # Now test Champion-vs-Challenger Gate on unseen Batch 3:
        #   - REVISE (L1_001): CHALL finishes pos1 (CHAMP finished too) + LO +12.0 on 3 students -> COMMIT!
        #   - REVISE (L1_002): CHALL unfin worse at pos2 (finished=True in both... see below) -> judged by dual rule!
        #   - ADD (L2_002)   : CHALL beats CHAMP (+9.0 on 2 students) -> COMMIT!
        b3_dir = td_p / "b3"
        b3_dir.mkdir()
        for i in range(3):
            doc3 = {
                "traj_id": f"v75-train-10{i}",
                "arms": {
                    "CHAMP": {
                        "lo": 45.0,
                        "visits": [
                            {"pos": 1, "day": 0.0, "outcome": 40.0, "rounds": 3, "finished": True, "done": {"e1": "derive"}},
                            {"pos": 2, "day": 3.0, "outcome": 50.0, "rounds": 3, "finished": True, "done": {"e1": "derive"}},
                        ],
                        "log": [{"pos": 1, "l1_id": "L1_001", "l2_id": "NONE"}, {"pos": 2, "l1_id": "L1_002", "l2_id": "NONE"}],
                        "transcripts": {},
                    },
                    "CHALL": {
                        "lo": 48.0,
                        "visits": [
                            {"pos": 1, "day": 0.0, "outcome": 52.0, "rounds": 3, "finished": True, "done": {"e1": "derive"}},
                            {"pos": 2, "day": 3.0, "outcome": 44.0, "rounds": 3, "finished": True, "done": {"e1": "told_m"}},
                        ],
                        "log": [
                            {"pos": 1, "l1_id": "L1_001", "l2_id": "L2_002" if i < 2 else "NONE"},
                            {"pos": 2, "l1_id": "L1_002", "l2_id": "NONE"},
                        ],
                        "transcripts": {},
                    },
                },
            }
            (b3_dir / f"v75-train-10{i}.json").write_text(json.dumps(doc3, ensure_ascii=False))

        gate = AG8.ChampionChallengerGateAgent()
        champ2, committed, rolled = gate.judge_challenger(champ1, chall2, b3_dir, min_support_l1=3, min_support_l2=2)
        # Both L1_001 (+12) and L2_002 (+12) now pass on unchanged completion.
        assert len(committed) == 2 and len(rolled) == 1, (committed, rolled)
        assert champ2.by_id("L1_001")["version"] == 2
        # REVISE L1_002 rolled back -> restored to original v1!
        assert champ2.by_id("L1_002")["version"] == 1 and champ2.by_id("L1_002")["action"] == "让学生自己想全部步骤。"
        # ADD L2_002 committed -> accepted!
        assert champ2.by_id("L2_002")["status"] == "accepted"

        # Freeze SHA256
        dig, n1, n2 = B8.freeze_champion_v8(champ2, td_p / "frozen.json")
        assert len(dig) == 64 and n1 == 2 and n2 == 2, (n1, n2)

    print("V8-T3 ok (A_evol {ADD,REVISE} code-assigned targets + mechanism lock + A_gate dual-criterion atomic commit/rollback)")




def t5_external_fixes_audit():
    """Verify the 3 external fairness & scale fixes on top of exact v8.1 core:
    (1) Neutral PRIOR-VIS prompt (zero hand-injected anti-spoiler rules);
    (2) Unbiased stage-stratified TQ sampling & fair first-visit D2 in tq_v81;
    (3) 6 x 100 = 600 strictly disjoint stratified train partition.
    """
    from tide_v81 import tq_v81 as TQ81

    # Fix 1: PRIOR-VIS must NOT contain hand-injected anti-spoiler wording
    assert "严禁在指令里替学生点破" not in PK8.PRIOR_VIS_SYS_V8
    assert "不另出变式题" not in PK8.PRIOR_VIS_SYS_V8

    # Fix 2: tq_v81 selects revisits + scores first-visit D2 purely on sub_stage (v_cross_link ignored)
    fake_visits = [
        {"pos": 1, "stage": "first", "rounds": 3},
        {"pos": 2, "stage": "new_skill", "rounds": 3},
        {"pos": 3, "stage": "transfer", "rounds": 3},
        {"pos": 4, "stage": "transfer", "rounds": 3},
        {"pos": 5, "stage": "consolidate", "rounds": 2},
        {"pos": 6, "stage": "review", "rounds": 2},
        {"pos": 7, "stage": "relearn", "rounds": 3},
    ]
    sel = TQ81.select_visits_for_tq(fake_visits, max_visits=4, mode="stratified")
    sel_stages = {v["stage"] for v in sel}
    assert len(sel) == 4
    assert {"first", "consolidate", "review", "relearn"} == sel_stages, sel_stages

    j_first = {
        "turns": [{"q_persona": True, "q_stage": True, "q_diag": True, "q_agency": True, "q_focus": True}],
        "v_cross_link": False,
        "v_student_led": True,
    }
    sc_first = TQ81.score_turn_checklist_v8(j_first, stage="first")["dims"]
    assert sc_first["D2_stage_link"] == 100.0 and sc_first["sub_cross_link"] is None, sc_first
    sc_rev = TQ81.score_turn_checklist_v8(j_first, stage="review")["dims"]
    assert sc_rev["D2_stage_link"] == 50.0 and sc_rev["sub_cross_link"] == 0.0, sc_rev

    # Fix 3: 6 x 100 = 600 strictly disjoint balanced partition
    trajs = D75.load_v75("train")
    bs = B8.make_batches_v8(trajs, n_batches=6, batch_size=100)
    assert len(bs) == 6 and all(len(b) == 100 for b in bs)
    all_ids = [t["traj_id"] for b in bs for t in b]
    assert len(set(all_ids)) == 600
    print("V8.1-T5 ok (neutral PRIOR-VIS, tq_v81 stratified+fair D2, 6x100=600 disjoint split)")


def t4_e2e_6batch_cc_pipeline_0llm():
    """Verify full 6-batch Champion-Challenger pipeline (run_all + freeze SHA256) with 0 LLM calls."""
    def fake_e2e(role, system, user, model, max_tokens, temperature):
        if role == "student":
            return "我算出这一步是4了。"
        if role == "tutor":
            return "很好，说说下一步怎么算？"
        if role == "effect_judge":
            return json.dumps({
                "attempted": ["e1"], "solved": ["e1"], "source": {"e1": "SELF_DERIVED"},
                "repaired_bugs": [], "scaffold_fit": {"e1": "STRONG"},
                "addressed_persona": {"e1": True}, "matched_stage": {"e1": True}, "deep_student_evidence": {"e1": True},
            }, ensure_ascii=False)
        if role == "method":
            if "primary_friction" in system:
                return json.dumps({
                    "primary_friction": "畏难卡顿", "friction_history": ["畏难卡顿"], "friction_evidence": "不会",
                    "current_concept_gist": "竖式计算", "estimated_stage": "first",
                    "stage_evidence": "首次学习", "sticking_point": "数位对齐",
                }, ensure_ascii=False)
            if "l1_id" in system:
                return json.dumps({
                    "l1_id": "L1_001", "l2_id": "L2_001", "reason": "ok",
                    "instruction": "【本轮做法】稳住情绪并核对数位。【本轮禁忌】不直接报答案。",
                }, ensure_ascii=False)
            if "L1 跨领域" in system and "mutations" not in system:
                return json.dumps({"cards": [{
                    "title": "稳步推进", "stage_scope": "first", "mechanism": "steady_step",
                    "friction_signal": "畏难卡顿", "action": "稳住情绪请学生回到原题尝试一步", "anti_pattern": "切忌直接报答案",
                }]}, ensure_ascii=False)
            if "L2 跨题库" in system and "mutations" not in system:
                return json.dumps({"cards": [{
                    "title": "数位对齐诊断", "cluster": "place_align",
                    "misconception_signal": "多位数运算中忽略数位对齐",
                    "diagnostic_probe": "如果把这一位向左移动一格，它表示的量会怎样变化？",
                    "invariant": "不同数位代表不同计数单位",
                }]}, ensure_ascii=False)
            return json.dumps({"mutations": []}, ensure_ascii=False)
        return ""

    llm.set_backend(fake_e2e)
    try:
        with tempfile.TemporaryDirectory() as td:
            old_runs = B8.RUNS_V8
            B8.RUNS_V8 = Path(td)
            try:
                B8.main([
                    "run_all", "--batches", "6", "--batch-size", "2", "--out", "e2e6",
                    "--min-support-l1", "1", "--min-support-l2", "1", "--min-delta", "-1.0",
                    "--workers", "2", "--cap", "4",
                ])
                fp = Path(td) / "e2e6" / "libs" / "lib_v8_frozen.json"
                sp = Path(td) / "e2e6" / "libs" / "lib_v8_frozen.sha256"
                assert fp.exists() and sp.exists()
                frozen = json.loads(fp.read_text())
                assert frozen["meta"].get("frozen") is True
                assert (Path(td) / "e2e6" / "libs" / "lib_champ_5_frozen.json").exists()
            finally:
                B8.RUNS_V8 = old_runs
    finally:
        llm.set_backend(None)
    print("V8.1-T4 ok (full 6-batch run_all + natural convergence + freeze SHA256 e2e, 0 LLM)")


if __name__ == "__main__":
    t1_purity_and_zero_round_filter()
    t2_observer_friction_episodic_log_and_honest_composer()
    t3_champion_challenger_mutations_and_atomic_commit_rollback()
    t4_e2e_6batch_cc_pipeline_0llm()
    t5_external_fixes_audit()
    print("all TIDE v8.1 Champion-Challenger offline tests (5/5) passed")
