"""TIDE v8: Champion-Challenger 4-Batch Iterative Builder & Unified Evaluation / Ablation Runner.

Clean 4-Batch Iterative Champion-Challenger Loop:
  - Batch 1: Run L_0 (A0) -> A_evol cold-start seed bootstrap -> Challenger L̃_1
  - Batch 2: Paired L_0 (A0) vs Challenger L̃_1 -> A_gate falsifies Δ<=0 -> Champion L_1
             -> A_evol global 2-call {ADD/SPLIT/REVISE} over L_1 failures -> Challenger L̃_2
  - Batch 3: Paired Champion L_1 vs Challenger L̃_2 -> A_gate atomic commit/rollback -> Champion L_2
             -> A_evol global 2-call {ADD/SPLIT/REVISE} over L_2 failures -> Challenger L̃_3
  - Batch 4: Paired Champion L_2 vs Challenger L̃_3 -> A_gate atomic commit/rollback -> Final Frozen L* (= L_3)

Reuses the exact v7.5.2 calibrated persona-free environment (`v75.env_v75`, `v75.judge_v75`, `v75.tq_v75`)
and high-revisit splits (`v7/data/v75/`), writing all outputs cleanly into `tide/v8/runs/`.
"""
import argparse
import collections
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from env7 import config as CFG
from env7 import data as DD7
from env7 import pilot as PL74
from env7 import prior_vis as PV74
from method import eval_v7 as EV74
from method import schema as SC
from stageenv import llm
from stageenv.methods import NoExperience
from tide63 import singleflight as SF
from v75 import data_v75 as D75
from v75 import env_v75 as E75
from v75 import pilot_v75 as PL75

from . import RUNS_V8
from . import agents_v8 as AG8
from . import pck_lib_v8 as PK8


def make_batches_v8(trajs, n_batches=6, batch_size=100):
    """Deterministically partition already-shuffled prefix into subtopic x persona stratified disjoint batches."""
    pool = list(trajs[: n_batches * batch_size])
    by_sp = collections.defaultdict(list)
    for t in pool:
        by_sp[(t["subtopic"], t["persona"])].append(t)
    for k in by_sp:
        by_sp[k].sort(key=lambda x: x["traj_id"])
    ordered = []
    for k in sorted(by_sp):
        ordered.extend(by_sp[k])
    batches = [[] for _ in range(n_batches)]
    for i, t in enumerate(ordered):
        b = i % n_batches
        if len(batches[b]) < batch_size:
            batches[b].append(t)
    return batches


def make_arm_v8(arm_name, lib_or_map, models, deploy_proposed=False):
    """Instantiate any eval or Champion-Challenger arm.

    `lib_or_map` can be a single `SC.Library` (for eval mode) OR a dict `{arm_name: (lib, deploy_proposed)}`
    so paired Champion (`CHAMP`) vs Challenger (`CHALL`) run cleanly side-by-side under CRN!
    """
    if isinstance(lib_or_map, dict) and arm_name in lib_or_map:
        lib_i, dp_i = lib_or_map[arm_name]
        return PK8.TIDEV8Method(lib_i, models=models, name=arm_name, deploy_proposed=bool(dp_i))
    lib = lib_or_map if not isinstance(lib_or_map, dict) else None

    if arm_name == "A0":
        return NoExperience()
    if arm_name == "GUIDED":
        return PV74.FixedStrategy("GUIDED", EV74.GUIDED_PROMPT)
    if arm_name == "LEARNLM":
        return PV74.FixedStrategy("LEARNLM", EV74.LEARNLM_PROMPT)
    if arm_name == "PRIOR-VIS":
        return PK8.PriorVisV8(models=models)
    if arm_name == "TIDE-v8":
        return PK8.TIDEV8Method(lib, models=models, name="TIDE-v8", deploy_proposed=deploy_proposed)
    if arm_name.startswith("TIDE-v8_"):
        ab = arm_name[len("TIDE-v8_"):]
        return PK8.TIDEV8Method(lib, models=models, name="TIDE-v8", ablate=ab, deploy_proposed=deploy_proposed)
    raise ValueError(f"Unknown v8 arm: {arm_name}")


def run_paired_trajs_v8(trajs, arms, lib_or_map, models, env_cfg, out_dir, workers=24, cap=96, deploy_proposed=False, mode="eval", rep=0):
    CFG.set_concurrency(cap)
    SF.install()
    E = DD7.load_elements()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = CFG.make_manifest(
        models,
        env_cfg=env_cfg,
        extra={"env_version": "v8.1", "mode": mode, "rep": int(rep), "arms": list(arms), "n": len(trajs), "traj_ids": [t["traj_id"] for t in trajs]},
    )
    manifest["extra"]["implementation_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(PK8.__file__), Path(AG8.__file__))}
    libs = lib_or_map if isinstance(lib_or_map, dict) else {"eval": (lib_or_map, deploy_proposed)}
    manifest["extra"]["card_pool_sha256"] = {k: hashlib.sha256(json.dumps(
        [AG8._version_key(c) for c in lib.active_cards(include_proposed=dp)]).encode()).hexdigest()
        for k, (lib, dp) in libs.items() if lib is not None}
    if any(out_dir.glob("v7*.json")):
        prior = json.loads((out_dir / "manifest.json").read_text(encoding="utf8"))
        if any(manifest.get(k) != prior.get(k) for k in ("extra", "models", "env")):
            raise ValueError(f"Refusing to mix incompatible runs in {out_dir}. Use a fresh --out.")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    llm.reset_counts()
    t0 = time.time()
    stat = {}
    arm_pool = ThreadPoolExecutor(max_workers=max(cap, workers * max(1, len(arms))))

    def run_one(t):
        f = out_dir / f"{t['traj_id']}.json"
        existing = {}
        if f.exists():
            try:
                existing = json.loads(f.read_text()).get("arms") or {}
            except Exception:
                existing = {}
        missing = [a for a in arms if a not in existing]
        if not missing:
            return "skip"
        for attempt in range(3):
            try:
                def one_arm(a_name):
                    llm.set_replicate(int(rep))
                    m = make_arm_v8(a_name, lib_or_map, models, deploy_proposed=deploy_proposed)
                    res = E75.run_v75(t, m, E, models=models, rep=int(rep), env_cfg=env_cfg)
                    return a_name, res, getattr(m, "log", None)

                futs = [arm_pool.submit(one_arm, a) for a in missing]
                outs = [fu.result() for fu in futs]
                by_arm = dict(existing)
                for a_name, res, log in outs:
                    visits_c = []
                    for v in res["visits"]:
                        cv = PL74._compact_visit(v)
                        cv["outcome_7d"] = v.get("outcome_7d")
                        cv["outcome_30d"] = v.get("outcome_30d")
                        cv["skill_short"] = v.get("skill_short")
                        cv["question_text"] = v.get("question_text")
                        cv["alpha"] = v["summary"].get("alpha")
                        cv["scaffold_fit"] = v["summary"].get("scaffold_fit")
                        cv["internalization"] = v["summary"].get("internalization")
                        cv["addressed_persona"] = v["summary"].get("addressed_persona")
                        cv["matched_stage"] = v["summary"].get("matched_stage")
                        cv["deep_student_evidence"] = v["summary"].get("deep_student_evidence")
                        visits_c.append(cv)
                    save_log = a_name.startswith(("TIDE", "PRIOR-VIS", "CHAMP", "CHALL"))
                    by_arm[a_name] = {
                        "lo": res["lo"],
                        "visits": visits_c,
                        "transcripts": {str(v["pos"]): v["transcript"] for v in res["visits"]},
                        "log": log if save_log else None,
                    }
                rec = {
                    "mode": mode,
                    "env_version": "v8.1",
                    "traj_id": t["traj_id"],
                    "uid": t["uid"],
                    "persona": t["persona"],
                    "subtopic": t["subtopic"],
                    "arms": by_arm,
                }
                f.write_text(json.dumps(rec, ensure_ascii=False))
                return "ok"
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    print("  fail", t["traj_id"], type(e).__name__, flush=True)
                    return "fail"
                time.sleep(3)
        return "fail"

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for k, fu in enumerate(as_completed([ex.submit(run_one, t) for t in trajs]), 1):
                r = fu.result()
                stat[r] = stat.get(r, 0) + 1
                if k % 10 == 0 or k == len(trajs):
                    print(
                        f"  [{mode}] {k}/{len(trajs)} {time.time() - t0:.0f}s {stat} calls={dict(llm.CALLS)} total={sum(llm.CALLS.values())}",
                        flush=True,
                    )
    finally:
        arm_pool.shutdown(wait=False)
    if stat.get("fail"):
        raise RuntimeError(f"Incomplete rollout: {stat}. Fix model access and resume the same output directory.")
    return out_dir


def report_v8(out_dir, primary_arm="TIDE-v8"):
    out_dir = Path(out_dir)
    data = [json.loads(p.read_text()) for p in sorted(out_dir.glob("v7*.json"))]
    if not data:
        raise ValueError(f"No trajectory files in {out_dir}")
    arms = list(data[0]["arms"].keys())
    if primary_arm not in arms:
        primary_arm = "CHALL" if "CHALL" in arms else arms[-1]

    overall = {}
    checklist_audit = {}
    for a in arms:
        m, lo, hi = PL75._boot([d["arms"][a]["lo"] for d in data])
        vis = [v for d in data for v in d["arms"][a]["visits"]]
        tut = [v for v in vis if v["rounds"] > 0]
        unfin = sum(1 for v in tut if not v["finished"])
        gave = sum(1 for v in vis if v["gave_up"])
        overall[a] = {
            "mean": round(m, 2),
            "ci95": [round(lo, 2), round(hi, 2)],
            "unfin": f"{unfin}/{len(tut)}",
            "unfin_rate": round(100.0 * unfin / max(1, len(tut)), 1),
            "gave_up": gave,
            "avg_r": round(float(np.mean([v["rounds"] for v in tut])), 2) if tut else 0.0,
        }
        ap_hits = ms_hits = de_hits = tot_el = 0
        alphas = []
        sf_cnt = collections.Counter()
        for v in tut:
            for e, done in v["done"].items():
                if not done or done == "recall_free":
                    continue
                tot_el += 1
                if (v.get("addressed_persona") or {}).get(e) is True:
                    ap_hits += 1
                if (v.get("matched_stage") or {}).get(e) is True:
                    ms_hits += 1
                if (v.get("deep_student_evidence") or {}).get(e) is True:
                    de_hits += 1
                sf = (v.get("scaffold_fit") or {}).get(e)
                if sf:
                    sf_cnt[sf] += 1
                al = (v.get("alpha") or {}).get(e)
                if al is not None:
                    alphas.append(float(al))
        den = max(1, tot_el)
        checklist_audit[a] = {
            "n_el": tot_el,
            "persona_hit": round(ap_hits / den, 3),
            "stage_hit": round(ms_hits / den, 3),
            "deep_hit": round(de_hits / den, 3),
            "STRONG_rate": round(sf_cnt["STRONG"] / den, 3),
            "POOR_rate": round(sf_cnt["POOR"] / den, 3),
            "mean_alpha": round(float(np.mean(alphas)), 3) if alphas else 1.0,
        }

    paired = {}
    for a in arms:
        if a == primary_arm:
            continue
        diffs = [d["arms"][primary_arm]["lo"] - d["arms"][a]["lo"] for d in data]
        m, lo, hi = PL75._boot(diffs)
        paired[f"{primary_arm}_vs_{a}"] = {
            "diff": round(m, 2),
            "ci95": [round(lo, 2), round(hi, 2)],
            "wins": f"{sum(x > 0 for x in diffs)}/{len(diffs)}",
        }

    macro5 = PL75._stage_macro_stats(data, arms, PL75._stage5, ["first", "new_or_transfer", "consolidate", "review", "relearn"], tide_key=primary_arm, field="outcome")
    macro5_30d = PL75._stage_macro_stats(data, arms, PL75._stage5, ["first", "new_or_transfer", "consolidate", "review", "relearn"], tide_key=primary_arm, field="outcome_30d")

    paper_lo_table = {}
    for a in arms:
        ps = macro5["per_stage"][a]
        paper_lo_table[a] = {
            "First": ps["first"],
            "Transfer": ps["new_or_transfer"],
            "Consol": ps["consolidate"],
            "Review": ps["review"],
            "Relearn": ps["relearn"],
            "LO_Avg": macro5["means"][a]["mean"],
            "LO_Avg_ci95": macro5["means"][a]["ci95"],
            "LO_30d_Avg": macro5_30d["means"][a]["mean"],
            "Overall_Micro": overall[a]["mean"],
            "unfin_rate": overall[a]["unfin_rate"],
        }

    rep = {
        "n_students": len(data),
        "arms": arms,
        "paper_lo_table": paper_lo_table,
        "overall": overall,
        "paired": paired,
        "macro_5stage": macro5,
        "macro_5stage_30d": macro5_30d,
        "checklist_audit": checklist_audit,
    }
    (out_dir / "report_v8.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
    print(json.dumps(paper_lo_table, ensure_ascii=False, indent=2))
    if macro5.get("paired"):
        print("Paired Macro-5:", json.dumps(macro5["paired"], ensure_ascii=False))
    return rep


def freeze_champion_v8(lib, out_path):
    """Freeze accepted Champion cards cleanly with SHA256."""
    frozen = lib.clone()
    for c in frozen.cards:
        if c.get("status") != "accepted":
            c["status"] = "inactive"
    frozen.meta["frozen"] = True
    frozen.meta["stage"] = "frozen"
    frozen.meta.pop("pending_mutations", None)
    for c in frozen.cards:
        (c.get("evidence") or {}).pop("pairs", None)
    frozen.meta["n_accepted_l1"] = sum(1 for c in frozen.cards if c["status"] == "accepted" and c["layer"] == "strategy")
    frozen.meta["n_accepted_l2"] = sum(1 for c in frozen.cards if c["status"] == "accepted" and c["layer"] == "pck")
    frozen.meta["n_accepted_total"] = frozen.meta["n_accepted_l1"] + frozen.meta["n_accepted_l2"]
    p = Path(out_path)
    frozen.save(p)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    p.with_suffix(".sha256").write_text(f"{digest}  {p.name}\n")
    return digest, frozen.meta["n_accepted_l1"], frozen.meta["n_accepted_l2"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "run_batch", "run_all", "freeze", "eval"))
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--batches", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--split", default="dev", choices=("train", "dev", "testA", "testB"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--lib", default="")
    ap.add_argument("--arms", default="A0,LEARNLM,PRIOR-VIS,TIDE-v8")
    ap.add_argument("--out", default="full_v81_6x100")
    ap.add_argument("--profile", default="v75_fast")
    ap.add_argument("--models", default="")
    ap.add_argument("--min-support-l1", type=int, default=3)
    ap.add_argument("--min-support-l2", type=int, default=2)
    ap.add_argument("--min-delta", type=float, default=0.0)
    ap.add_argument("--unfin-tol", type=float, default=0.03, help="max allowed paired unfinished-rate regression for ADD mutations")
    ap.add_argument("--revise-lo-floor", type=float, default=-1.0, help="deprecated compatibility option; all edits now use min-delta and unfin-tol")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--cap", type=int, default=128)
    ap.add_argument("--deploy-proposed", action="store_true")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--allow-test", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "plan":
        batches = make_batches_v8(D75.load_v75("train"), n_batches=a.batches, batch_size=a.batch_size)
        seen = set()
        for bi, bt in enumerate(batches, 1):
            uids = {t["uid"] for t in bt}
            assert not (seen & uids)
            seen |= uids
            sc = dict(collections.Counter(t["subtopic"].split("----")[-1] for t in bt))
            pc = dict(collections.Counter(t["persona"] for t in bt))
            print(f"Batch {bi}: n={len(bt)} | subtopics={sc} | personas={min(pc.values())}..{max(pc.values())}")
        return

    if a.cmd == "eval":
        if a.split in ("testA", "testB") and not a.allow_test:
            raise SystemExit("Refusing to run testA/testB without explicit --allow-test flag.")
        from stageenv import llm as SLLM
        if a.rep != 0:
            SLLM.set_replicate(a.rep)
        models = D75.resolve_v75_models(profile=a.profile, overrides=a.models)
        env_cfg = dict(CFG.DEFAULT_ENV, sigma=float(a.sigma))
        lib = SC.Library.load(a.lib) if a.lib else None
        arms = [x.strip() for x in a.arms.split(",") if x.strip()]
        trajs = D75.load_v75(a.split)[a.offset: a.offset + a.n]
        out_dir = RUNS_V8 / a.out
        run_paired_trajs_v8(
            trajs, arms, lib, models, env_cfg, out_dir,
            workers=a.workers, cap=a.cap, deploy_proposed=bool(a.deploy_proposed), mode="eval", rep=int(a.rep),
        )
        report_v8(out_dir, primary_arm="TIDE-v8")
        return

    root = RUNS_V8 / a.out
    lib_dir = root / "libs"
    lib_dir.mkdir(parents=True, exist_ok=True)

    if a.cmd == "freeze":
        champs = sorted(lib_dir.glob("lib_champ_*.json"))
        if not champs:
            raise SystemExit(f"No Champion library found in {lib_dir}")
        lib = SC.Library.load(champs[-1])
        dig, n1, n2 = freeze_champion_v8(lib, lib_dir / "lib_v8_frozen.json")
        print(f"Frozen final Champion ({champs[-1].name}) -> {n1+n2} accepted cards (L1={n1}, L2={n2}, sha256={dig[:16]}...)")
        return

    if a.cmd == "run_all":
        for bi in range(1, a.batches + 1):
            print(f"\n==================== V8 CHAMPION-CHALLENGER BATCH {bi}/{a.batches} ====================", flush=True)
            main([
                "run_batch", "--batch", str(bi), "--batches", str(a.batches), "--batch-size", str(a.batch_size),
                "--out", a.out, "--profile", a.profile, "--models", a.models,
                "--min-support-l1", str(a.min_support_l1), "--min-support-l2", str(a.min_support_l2),
                "--min-delta", str(a.min_delta), "--unfin-tol", str(a.unfin_tol), "--workers", str(a.workers), "--cap", str(a.cap),
            ])
        main(["freeze", "--out", a.out])
        return

    models = D75.resolve_v75_models(profile=a.profile, overrides=a.models)
    env_cfg = dict(CFG.DEFAULT_ENV)
    batches = make_batches_v8(D75.load_v75("train"), n_batches=a.batches, batch_size=a.batch_size)
    b = a.batch
    bt = batches[b - 1]
    evolver = AG8.ExperienceEvolverAgent(models=models)
    gate = AG8.ChampionChallengerGateAgent()

    # Batch 1: Cold-start A0 bootstrap -> Challenger L̃_1
    if b == 1:
        bdir = root / "batch1_a0_bootstrap"
        run_paired_trajs_v8(bt, ["A0"], None, models, env_cfg, bdir, workers=a.workers, cap=a.cap, mode="bootstrap")
        report_v8(bdir, primary_arm="A0")
        seed_path = lib_dir / "lib_chall_1.json"
        if seed_path.exists():
            seed = SC.Library.load(seed_path)
            print(f"[B1] Reusing existing Challenger L̃_1 ({len(seed.cards)} cards: L1={seed.meta.get('n_l1')}, L2={seed.meta.get('n_l2')})")
        else:
            seed = evolver.bootstrap_seed(bdir, source_arm="A0")
            seed.save(seed_path)
            print(f"[B1] Cold-start A0 -> Challenger L̃_1 ({len(seed.cards)} cards: L1={seed.meta['n_l1']}, L2={seed.meta['n_l2']})")
        return

    # Batch 2: Paired A0 (L_0) vs Challenger L̃_1 -> A_gate -> Champion L_1 -> A_evol -> Challenger L̃_2
    if b == 2:
        chall1 = SC.Library.load(lib_dir / "lib_chall_1.json")
        bdir = root / "batch2_l0_vs_chall1"
        run_paired_trajs_v8(
            bt, ["A0", "CHALL"], {"CHALL": (chall1, True)}, models, env_cfg, bdir,
            workers=a.workers, cap=a.cap, mode="b2_vs_a0",
        )
        report_v8(bdir, primary_arm="CHALL")
        champ1, cnt = gate.select_bootstrap_champion(
            chall1, bdir, chall_arm="CHALL", ref_arm="A0",
            min_support_l1=a.min_support_l1, min_support_l2=a.min_support_l2, min_delta=a.min_delta, unfin_tol=a.unfin_tol,
        )
        champ1.save(lib_dir / "lib_champ_1.json")
        dig1, n1, n2 = freeze_champion_v8(champ1, lib_dir / "lib_champ_1_frozen.json")
        print(f"[B2] A_gate (CHALL_1 vs A0) -> {cnt} | Champion L_1 frozen={n1+n2} (L1={n1}, L2={n2}, sha={dig1[:12]})")

        if b < a.batches:
            chall2, muts = evolver.propose_challenger(champ1, bdir, diag_arm="CHALL", ref_arm="A0", born_batch=2)
            chall2.save(lib_dir / "lib_chall_2.json")
            print(f"[B2] A_evol proposed {len(muts)} atomic mutations -> Challenger L̃_2: {[(m['mut_id'], m['op'], m['card_ids']) for m in muts]}")
        return

    # Batch k >= 3: Paired Champion L_{k-2} vs Challenger L̃_{k-1} -> A_gate atomic commit/rollback -> Champion L_{k-1}
    prev_gen = b - 2
    cur_gen = b - 1
    champ_prev = SC.Library.load(lib_dir / f"lib_champ_{prev_gen}.json")
    chall_cur = SC.Library.load(lib_dir / f"lib_chall_{cur_gen}.json")
    pending = chall_cur.meta.get("pending_mutations") or []

    bdir = root / f"batch{b}_champ{prev_gen}_vs_chall{cur_gen}"
    if not pending and not any(c.get("status") == "validating" for c in chall_cur.cards):
        print(f"[B{b}] Challenger L̃_{cur_gen} has 0 pending mutations (library converged!) -> carrying Champion L_{prev_gen} forward as L_{cur_gen}.")
        champ_cur = champ_prev.clone()
        champ_cur.meta["role"] = f"champion_{cur_gen}"
        champ_cur.meta["converged"] = True
        champ_cur.save(lib_dir / f"lib_champ_{cur_gen}.json")
        freeze_champion_v8(champ_cur, lib_dir / f"lib_champ_{cur_gen}_frozen.json")
        if b < a.batches:
            chall_next = champ_cur.clone()
            chall_next.meta["pending_mutations"] = []
            chall_next.save(lib_dir / f"lib_chall_{cur_gen + 1}.json")
        return

    run_paired_trajs_v8(
        bt,
        ["CHAMP", "CHALL"],
        {"CHAMP": (champ_prev, False), "CHALL": (chall_cur, True)},
        models,
        env_cfg,
        bdir,
        workers=a.workers,
        cap=a.cap,
        mode=f"b{b}_champ{prev_gen}_vs_chall{cur_gen}",
    )
    report_v8(bdir, primary_arm="CHALL")
    champ_cur, committed, rolled_back = gate.judge_challenger(
        champ_prev, chall_cur, bdir, champ_arm="CHAMP", chall_arm="CHALL",
        min_support_l1=a.min_support_l1, min_support_l2=a.min_support_l2, min_delta=a.min_delta,
        unfin_tol=a.unfin_tol, revise_lo_floor=a.revise_lo_floor,
    )
    champ_cur.meta["role"] = f"champion_{cur_gen}"
    champ_cur.save(lib_dir / f"lib_champ_{cur_gen}.json")
    dig_c, n1, n2 = freeze_champion_v8(champ_cur, lib_dir / f"lib_champ_{cur_gen}_frozen.json")
    print(
        f"[B{b}] A_gate (CHALL_{cur_gen} vs CHAMP_{prev_gen}, overall={champ_cur.meta.get('overall_chall_vs_champ'):+.2f}) -> "
        f"COMMIT={len(committed)} {[(x['op'], x['card_ids'], x['delta_vs_champ']) for x in committed]} | "
        f"ROLLBACK={len(rolled_back)} {[(x['op'], x['card_ids'], x['delta_vs_champ']) for x in rolled_back]} | "
        f"Champion L_{cur_gen} frozen={n1+n2} (L1={n1}, L2={n2}, sha={dig_c[:12]})"
    )

    if b < a.batches:
        # Evolve from the better-performing arm's residual failures on this batch (CHALL if mutations committed, else CHAMP)
        diag_arm = "CHALL" if committed and not rolled and not any(c["status"] == "validating" for c in champ_cur.cards) else "CHAMP"
        ref_arm = "CHAMP" if diag_arm == "CHALL" else "CHALL"
        chall_next, muts = evolver.propose_challenger(champ_cur, bdir, diag_arm=diag_arm, ref_arm=ref_arm, born_batch=b)
        chall_next.save(lib_dir / f"lib_chall_{cur_gen + 1}.json")
        print(f"[B{b}] A_evol proposed {len(muts)} atomic mutations -> Challenger L̃_{cur_gen + 1}: {[(m['mut_id'], m['op'], m['card_ids']) for m in muts]}")


if __name__ == "__main__":
    main(sys.argv[1:])
