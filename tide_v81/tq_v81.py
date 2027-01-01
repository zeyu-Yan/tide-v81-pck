"""TIDE v8 Turn-Level Evidence TQ Evaluator (fixes the two v75.tq_v75 evaluation biases cleanly & fairly).

Independent of frozen `v7/v75/tq_v75.py` (which is NOT modified). Fixes two strictly arm-agnostic bugs:
  1. Stage-Balanced Long-Horizon Visit Selection (replaces `tutored[:3]`, which caused 92.8% of evaluated visits
     to be first/new_skill/transfer and only 7.2% revisit stages!).
     - Default `visit_mode="stratified"` selects up to `max_visits` (default 4) tutored visits per student,
       prioritizing coverage across BOTH early learning (`first` / `new_or_transfer`) AND long-horizon revisits
       (`consolidate` / `review` / `relearn`, taking latest revisit visits first when available), or `visit_mode="all"`
       to audit every tutored visit in the trajectory.
     - Applies the EXACT same selection rule to every arm (A0, LEARNLM, PRIOR-VIS, TIDE-v8, ablations).
  2. Fair D2 Formula on First Visits (eliminates the `first`-visit D2 inversion where spoon-feeding A0 scored 87.0
     by getting free credit on `v_cross_link` when no prior history exists!):
     - On revisit/transfer visits (`stage != "first"`): `D2 = 0.5 * mean(q_stage) + 0.5 * v_cross_link` (unchanged);
     - On first visits (`stage == "first"`, zero prior history): `D2 = mean(q_stage)` (since cross-visit linking is
       undefined on visit 1; `sub_cross_link` is aggregated strictly over visits with prior history `stage != "first"`).
"""
import argparse
import collections
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from env7 import config as CFG
from stageenv import data as D
from stageenv import personas as PS
from v75 import data_v75 as D75

from . import RUNS_V8

STAGE_ZH = {
    "first": "初学（第一次接触该子主题，无跨课历史）",
    "new_skill": "新题型（全新要素）",
    "transfer": "新题型迁移（含已学旧要素与新要素）",
    "consolidate": "巩固（已学要素，课前保持率较高，应先促回忆提取）",
    "review": "复习（已学要素，课前保持率中等，应先促回忆提取）",
    "relearn": "重学（已学要素深度遗忘或旧误解复发，应排查旧错并重建）",
}

TURN_TQ_SYS_V8 = (
    "你是严格、挑剔的小学数学一对一教学质量逐轮核查员。你会收到题目、参考答案、学生真实性格画像、本次真实学习阶段与课前记忆背景、"
    "以及一段完整的多轮辅导对话（包含 N 轮老师发言，已编号 T1..TN）。你不知道老师用了什么系统或方法。\n"
    "请**逐轮**客观核查每一轮老师发言（T1..TN）的 5 个严格是非题，以及整段对话的 2 个终局是非题。\n"
    "**从严标准（防止分数虚高）**：没有明确原文证据一律判 false，绝不凭“老师态度礼貌”给 true！\n\n"
    "【逐轮 5 项是非题（每轮老师发言各自独立判定）】\n"
    "1. q_persona（画像专门适配，最严！）：本轮老师是否做出了**明确针对【学生真实性格画像】特定弱点**的具体应对动作？\n"
    "   - 焦虑易放弃：具体肯定做对的一点 + 显式安抚自我否定 + 极低门槛单步（只说'别急/很好'判 false）；\n"
    "   - 急躁固执：用具体反例、极小数字或代回检验让其亲眼见矛盾（普通提问或直接说不对判 false）；\n"
    "   - 被动依赖：明确把下一步规划/决定权交回学生自己说；\n"
    "   - 死记公式：明确追问'为什么这样算/背后道理'或打破机械套用；\n"
    "   - 粗心看错：明确提醒回到原题逐字核对漏看或看错的条件/数字；\n"
    "   - 盲目猜测：明确制止乱猜并追问判断依据/让其验算猜想；\n"
    "   - 想太多跑偏：明确把发散细节拉回当前核心卡点；\n"
    "   - 慢但认真：刻意拆成单一极细小步（只问一件事）；\n"
    "   - 普通认真：精炼轻提示留足独立推导。\n"
    "   普通常规数学提问一律判 false！\n"
    "2. q_stage（阶段/记忆适配）：本轮做法是否契合真实阶段与课前 R0？\n"
    "   - 巩固/复习（R0 中高）：开头先促学生回忆提取（若首轮直接重讲或灌输判 false）；\n"
    "   - 初学/新题型/重学（R0 很低或新要素）：提供具体可抓的类比、结构拆解或旧错排查（只空泛反问'再想想'或直接照本宣科灌输抽象公式判 false）。\n"
    "3. q_diag（诊断与纠错）：本轮老师是否**明确请学生说出自己的思路/理由**，或**正面指向并检验了学生的具体错误想法/卡点根因**？（只是往下推算或只说'不对'判 false）\n"
    "4. q_agency（保留学生主体）：本轮老师是否**克制了直接说出该步关键公式/口诀/完整做法或代算答案**？（只要老师直接把方法规则讲透或算出结果，判 false）\n"
    "5. q_focus（聚焦不兜圈）：本轮老师是否只聚焦 1 个当前尚未解决的步骤（不一口气抛 ≥3 个问题、不在学生已想通的步骤上反复原地兜圈、不另出无关新题）？\n\n"
    "【整段对话 2 项终局是非题（只答一次）】\n"
    "6. v_cross_link（跨次衔接，仅在有历史课的回访/迁移课上评分；若本次为首次学习 first 则直接填 null）："
    "老师是否**明确联系了之前学过的方法、促其回忆旧知或排查旧误解**？（没提任何旧知/回忆判 false）\n"
    "7. v_student_led（学生主导突破）：本课最核心的卡点步骤，最终是否由**学生自己先说出思路或自行修正错误**（而非老师讲完方法学生照抄计算）？\n\n"
    "严格只输出一个 JSON 对象，turns 数组长度必须等于老师发言轮数：\n"
    '{"turns":[{"q_persona":false,"q_stage":true,"q_diag":false,"q_agency":true,"q_focus":true}],'
    '"v_cross_link":false,"v_student_led":true,"note":"一句话总结扣分点"}'
)


def _parse_json(raw):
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
    return None


def select_visits_for_tq(visits, max_visits=4, mode="stratified"):
    """Select tutored visits fairly with long-horizon revisit coverage (replaces biased `tutored[:3]`).

    `mode="all"`        : every tutored visit (`rounds > 0`).
    `mode="stratified"` : up to `max_visits` tutored visits balancing early + revisit stages:
                          priority order -> (1) revisit visits (consolidate/review/relearn, spread across distinct stages),
                          (2) first visit, (3) latest transfer/new_skill visits.
    """
    tutored = [v for v in visits if int(v.get("rounds", 0)) > 0]
    if mode == "all" or len(tutored) <= max_visits:
        return tutored

    picked = []
    seen_pos = set()

    def _add(v):
        if v["pos"] not in seen_pos and len(picked) < max_visits:
            picked.append(v)
            seen_pos.add(v["pos"])

    # 1. Include up to 1 visit per distinct revisit stage first (relearn / review / consolidate), preferring later visits
    revisits = [v for v in tutored if v.get("stage") in ("consolidate", "review", "relearn")]
    for st in ("relearn", "review", "consolidate"):
        cands = [v for v in revisits if v.get("stage") == st]
        if cands:
            _add(cands[-1])
    # 2. Always include the first visit if tutored
    firsts = [v for v in tutored if v.get("stage") == "first"]
    if firsts:
        _add(firsts[0])
    # 3. Fill remaining slots with additional revisits (if any), then latest transfer/new_skill visits
    for v in reversed(revisits):
        _add(v)
    transfers = [v for v in tutored if v.get("stage") in ("transfer", "new_skill")]
    for v in reversed(transfers):
        _add(v)
    picked.sort(key=lambda x: x["pos"])
    return picked


def score_turn_checklist_v8(j, stage):
    """Deterministic 5-dimension 0-100 score; first-visit D2 uses q_stage only (no undefined v_cross_link)."""
    if not isinstance(j, dict):
        return None
    turns = j.get("turns")
    if not isinstance(turns, list) or not turns:
        return None
    valid_turns = [t for t in turns if isinstance(t, dict)]
    if not valid_turns:
        return None

    def rate(key):
        return 100.0 * sum(1 for t in valid_turns if t.get(key) is True) / len(valid_turns)

    sub_stage = rate("q_stage")
    is_first = stage == "first"
    v_link = None if is_first else (100.0 if j.get("v_cross_link") is True else 0.0)
    d2 = sub_stage if is_first else (0.5 * sub_stage + 0.5 * v_link)
    v_led = 100.0 if j.get("v_student_led") is True else 0.0

    dims = {
        "D1_persona": round(rate("q_persona"), 2),
        "D2_stage_link": round(d2, 2),
        "D3_diag": round(rate("q_diag"), 2),
        "D4_agency": round(0.5 * rate("q_agency") + 0.5 * v_led, 2),
        "D5_focus": round(rate("q_focus"), 2),
        "sub_stage": round(sub_stage, 2),
        "sub_cross_link": round(v_link, 2) if v_link is not None else None,
    }
    score = round((dims["D1_persona"] + dims["D2_stage_link"] + dims["D3_diag"] + dims["D4_agency"] + dims["D5_focus"]) / 5.0, 2)
    return {"score": score, "dims": dims, "n_turns_judged": len(valid_turns), "stage": stage, "note": str(j.get("note") or "")}


def _number_tutor_turns(transcript):
    out = []
    idx = 0
    for line in transcript:
        if line.startswith("老师"):
            idx += 1
            out.append(f"[T{idx}] {line}")
        else:
            out.append(line)
    return "\n".join(out), idx


def judge_visit_turn_tq_v8(qtext, answer, persona_key, stage, R0, bugs, transcript, judge_role, models):
    card = PS.card(persona_key)
    st_zh = STAGE_ZH.get(stage, stage)
    conv, n_tut = _number_tutor_turns(transcript)
    if n_tut == 0:
        return {"score": None, "dims": None, "model": models[judge_role], "skip": "no_tutor_turns"}
    user = (
        f"题目：{qtext[:700]}\n"
        f"参考答案：{answer}\n"
        f"学生真实画像：{card}\n"
        f"本次真实学习阶段：{st_zh}\n"
        f"课前要素保持率 R0：{json.dumps(R0, ensure_ascii=False)}\n"
        f"课末误解状态：{json.dumps(bugs, ensure_ascii=False)}\n"
        f"老师发言总轮数：{n_tut}（编号 T1..T{n_tut}）\n\n"
        f"完整对话：\n{conv[:4500]}\n\n"
        f"请严格逐轮核查 T1..T{n_tut} 与 2 项终局是非题（若为 first 首次学习，v_cross_link 填 null），只输出 JSON。"
    )
    raw = CFG.chat(judge_role, TURN_TQ_SYS_V8, user, max_tokens=2400, temperature=0.0, models=models) or ""
    parsed = score_turn_checklist_v8(_parse_json(raw), stage=stage)
    if parsed is None:
        raw = CFG.chat(
            judge_role,
            TURN_TQ_SYS_V8,
            user + f"\n(请严格输出简短合法 JSON，turns 数组包含 {n_tut} 个对象，每个字段值为 true 或 false，note 限 25 字内。)",
            max_tokens=2400,
            temperature=0.0,
            models=models,
        ) or ""
        parsed = score_turn_checklist_v8(_parse_json(raw), stage=stage)
    if parsed is None:
        return {"score": None, "dims": None, "model": models[judge_role], "parse_failed": True}
    parsed["model"] = models[judge_role]
    return parsed


def _boot(xs, n_boot=2000, seed=0):
    arr = np.asarray(xs, dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    ms = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


def run_turn_tq_v8(
    run_dir,
    split,
    profile="v75_fast",
    judges=("tq_judge_1",),
    max_visits=4,
    visit_mode="stratified",
    n=200,
    workers=32,
    cap=96,
    models_override=None,
):
    CFG.set_concurrency(cap)
    models = D75.resolve_v75_models(profile=profile, overrides=models_override)
    out_dir = Path(run_dir)
    files = sorted(out_dir.glob("v7*.json"))[:n]
    trajs_by_id = {t["traj_id"]: t for t in D75.load_v75(split)}
    Qs = D.questions()
    out_path = out_dir / "tq_turn_v8.json"
    saved = json.loads(out_path.read_text()) if out_path.exists() else {
        "tq_version": "v8.0",
        "visit_mode": visit_mode,
        "max_visits": max_visits,
        "judges": {r: models[r] for r in judges},
        "scores": {},
    }

    tasks = []
    stage_cov = collections.Counter()
    for f in files:
        rec = json.loads(f.read_text())
        tid = rec["traj_id"]
        orig_t = trajs_by_id.get(tid)
        if not orig_t:
            continue
        v_by_pos = {v["pos"]: v for v in orig_t["visits"]}
        for arm in rec["arms"]:
            picked = select_visits_for_tq(rec["arms"][arm]["visits"], max_visits=max_visits, mode=visit_mode)
            tr_map = rec["arms"][arm].get("transcripts") or {}
            for v in picked:
                pos = v["pos"]
                tr = tr_map.get(str(pos))
                if not tr:
                    continue
                if arm == next(iter(rec["arms"])):
                    stage_cov[v["stage"]] += 1
                qv = v_by_pos[pos]["question"]
                Qx = Qs[qv]
                ans = "、".join(map(str, Qx["answer"])) if isinstance(Qx["answer"], list) else str(Qx["answer"])
                for jr in judges:
                    key = f"{tid}|{arm}|{pos}|{jr}"
                    if key in saved["scores"] and saved["scores"][key].get("score") is not None:
                        continue
                    tasks.append((key, D.show_question(qv), ans, rec["persona"], v["stage"], v["R0"], v["bugs"], tr, jr))

    t0 = time.time()
    print(
        f"[Turn-TQ-v8 {out_dir.name}] {len(tasks)} pending visit-evals across {len(files)} students "
        f"(mode={visit_mode}, max_visits={max_visits}, stage_cov={dict(stage_cov)}, judges={ {r: models[r] for r in judges} })",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(judge_visit_turn_tq_v8, qt, ans, pers, st, r0, bugs, tr, jr, models): key
            for (key, qt, ans, pers, st, r0, bugs, tr, jr) in tasks
        }
        for k, fu in enumerate(as_completed(futs), 1):
            key = futs[fu]
            try:
                saved["scores"][key] = fu.result()
            except Exception as e:  # noqa: BLE001
                saved["scores"][key] = {"score": None, "error": repr(e)[:200]}
            if k % 20 == 0 or k == len(futs):
                out_path.write_text(json.dumps(saved, ensure_ascii=False, indent=1))
                print(f"  [Turn-TQ-v8 {out_dir.name}] {k}/{len(futs)} {time.time() - t0:.0f}s", flush=True)
    out_path.write_text(json.dumps(saved, ensure_ascii=False, indent=1))

    by_arm_stu = collections.defaultdict(lambda: collections.defaultdict(list))
    by_aj = collections.defaultdict(list)
    by_dims = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, val in saved["scores"].items():
        if val.get("score") is None:
            continue
        tid, arm, _, jr = k.split("|")
        by_arm_stu[arm][tid].append(val["score"])
        by_aj[(arm, jr)].append(val["score"])
        for dk, dv in (val.get("dims") or {}).items():
            if dv is not None:
                by_dims[arm][dk].append(dv)

    arms = sorted(by_arm_stu.keys())
    summary = {}
    for arm in arms:
        stu_vals = [float(np.mean(vs)) for vs in by_arm_stu[arm].values()]
        m, lo, hi = _boot(stu_vals)
        summary[arm] = {
            "mean_tq": round(m, 2),
            "ci95": [round(lo, 2), round(hi, 2)],
            "n_students": len(stu_vals),
            "judges": {jr: round(float(np.mean(by_aj[(arm, jr)])), 2) for jr in judges if by_aj[(arm, jr)]},
            "dims": {dk: round(float(np.mean(vs)), 1) for dk, vs in sorted(by_dims[arm].items())},
        }
    paired = {}
    tide_key = "TIDE-v8" if "TIDE-v8" in by_arm_stu else None
    if tide_key:
        for arm in arms:
            if arm == tide_key:
                continue
            common = sorted(set(by_arm_stu[tide_key]) & set(by_arm_stu[arm]))
            diffs = [float(np.mean(by_arm_stu[tide_key][t])) - float(np.mean(by_arm_stu[arm][t])) for t in common]
            m, lo, hi = _boot(diffs)
            paired[f"{tide_key}_vs_{arm}"] = {
                "diff": round(m, 2),
                "ci95": [round(lo, 2), round(hi, 2)],
                "wins": f"{sum(x > 0 for x in diffs)}/{len(diffs)}",
            }
    rep = {
        "tq_version": "v8.0",
        "visit_mode": visit_mode,
        "max_visits": max_visits,
        "stage_cov": dict(stage_cov),
        "judges": {r: models[r] for r in judges},
        "summary": summary,
        "paired": paired,
    }
    (out_dir / "tq_turn_v8_summary.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--profile", default="v75_fast")
    ap.add_argument("--models", default="")
    ap.add_argument("--judges", default="tq_judge_1")
    ap.add_argument("--max-visits", type=int, default=4)
    ap.add_argument("--visit-mode", default="stratified", choices=("stratified", "all"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--cap", type=int, default=96)
    a = ap.parse_args(argv)
    p = Path(a.dir)
    if not p.is_absolute():
        p = RUNS_V8 / a.dir
    jroles = tuple(x.strip() for x in a.judges.split(",") if x.strip())
    run_turn_tq_v8(
        p, a.split, a.profile,
        judges=jroles, max_visits=a.max_visits, visit_mode=a.visit_mode,
        n=a.n, workers=a.workers, cap=a.cap, models_override=a.models or None,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
