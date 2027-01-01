"""Focused contracts for two-pass PCK. No remote LLM, no scored student simulation."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tide_v81 import agents_v8 as ag, pck_lib_v8 as pk, build_v8 as build
from method.schema import Library

def library():
    l1 = pk.normalize_v8_card(dict(title="起步", stage_scope="first", mechanism="entry",
        friction_signal="畏难退缩", action="在当前原题选择最容易的一处尝试", anti_pattern="不代答"),"L1_001","strategy","mock")
    l2 = pk.normalize_v8_card(dict(title="基准", cluster="reference_quantity",
        misconception_signal="比较基准不明", diagnostic_probe="找出句中用作参照的量再核对", invariant="比较双方共用相同基准"),
        "L2_001","pck","mock")
    for c in (l1,l2):
        c["status"]="accepted"
    return Library([l1,l2],meta={})

BASE="【本轮做法】先试一小步。【本轮禁忌】不代答。"
APPLY=dict(decision="APPLY", l2_id="L2_001", kind="impasse", student_quote="谁是基准", relation="参照量",
           action="先圈出原句拿来作比较的对象。")
VIEW=dict(pos=1, dialogue=["学生:谁是基准呀？"], question="比较题", history=[])


def record(sid, gain, hit=True, finished=True):
    def arm(t):
        return dict(lo=50+t*gain,visits=[dict(pos=1, outcome=50+t*gain, rounds=1, day=0, finished=(not t or finished), done={})],
                    log=[dict(pos=1, l1_id="L1_001", l2_id="L2_001" if t and hit else "NONE",
                              primary_friction="畏难退缩",est_stage="first")],
                    transcripts={"1":["学生:谁是基准呀？","老师:看看原句。","学生:我不会。"]})
    return dict(traj_id=f"v75-{sid}",uid=sid,arms=dict(A0=arm(0), CHAMP=arm(0), CHALL=arm(1)))


class Contracts(unittest.TestCase):
    def test_base_fallback_and_evidence(self):
        for resp in ({}, {"decision":"NONE"},dict(APPLY,student_quote="学生没说过"),dict(APPLY,l2_id="bad"),
                     dict(APPLY,action="改写【本轮禁忌】代答"),dict(APPLY,kind=""),dict(APPLY,action="哪步？为什么？")):
            with self.subTest(resp=resp), patch.object(pk.CFG, "chat",return_value=json.dumps(resp)):
                actual, audit=pk._refine(BASE,library().cards[1:],VIEW["dialogue"],"context",None,None)
                self.assertEqual(BASE,actual)
                self.assertEqual(audit["l2_id"],"NONE")

    def test_equivalent_base_and_repeat(self):
        calls=[]
        def respond(_,sys,user,**kw):
            calls.append((sys,user))
            if sys==pk.OBSERVER_SYS_V8:
                return json.dumps(dict(primary_friction="畏难退缩",estimated_stage="first"))
            if sys==pk.COMPOSER_SYS_V8:
                return json.dumps(dict(l1_id="L1_001",instruction=BASE))
            self.assertEqual(sys,pk.REFINER_SYS)
            return json.dumps(APPLY)
        with patch.object(pk.CFG,"chat",side_effect=respond):
            full=pk.TIDEV8Method(library())
            only=pk.TIDEV8Method(library(),ablate="l1_only")
            a=full.experience(VIEW)
            b=only.experience(VIEW)
            self.assertEqual(calls[1],calls[4])
            self.assertNotIn("L2_001",calls[1][1])
            self.assertIn("不代答",a)
            self.assertNotEqual(a,b)
            view=dict(VIEW, dialogue=VIEW["dialogue"]+["老师:先圈出来。","学生:谁是基准？"])
            self.assertEqual(full.experience(view),only.experience(view))
            self.assertEqual([x["l2_id"] for x in full.log],["L2_001","NONE"])
            self.assertEqual(sum(x[0]==pk.REFINER_SYS for x in calls),1)

    def test_gate_and_duplicate_visit(self):
        card=library().cards[1]
        def add(sid,d,du,prior=None,ref="same"):
            return ag._evidence({(sid,"samevisit"):({"L2_001"},[d,du,50])},[card],"CHAMP",ref,prior)
        e=add("s",6,0)
        self.assertEqual(ag._decision(e,2,0,.03),"validating")
        e=add("s",6,0,e)
        self.assertEqual(e["support_students"],1)
        e=add("t",-4,0,e)
        self.assertEqual(e["delta_vs_ref"],1)
        self.assertEqual(ag._decision(e,2,0,.03),"accepted")
        self.assertEqual(ag._decision(add("u",8,1,e),2,0,.03),"inactive")
        self.assertEqual(add("v",10,0,e,"changed")["support_students"],1)
        card["action"]="different"
        self.assertEqual(add("q",10,0,e)["support_students"],1)

    def test_zero_support_carry_freeze(self):
        g=ag.ChampionChallengerGateAgent()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"v75-one.json"
            p.write_text(json.dumps(record(1,5,False)),encoding="utf8")
            champ,_=g.select_bootstrap_champion(library(),d,min_support_l1=1)
            self.assertEqual(champ.by_id("L2_001")["status"],"validating")
            fp=Path(d)/"freeze.json"
            self.assertEqual(build.freeze_champion_v8(champ,fp)[2],0)
            for sid,gain in [(2,6),(3,-2)]:
                p.write_text(json.dumps(record(sid,gain)),encoding="utf8")
                champ,_,_=g.judge_challenger(champ,champ.clone(),d,min_support_l2=2)
            self.assertEqual(champ.by_id("L2_001")["status"],"accepted")
            self.assertEqual(champ.by_id("L2_001")["evidence"]["delta_vs_ref"],2)
            self.assertEqual(build.freeze_champion_v8(champ,fp)[2],1)

    def test_repair_queue_and_parent(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"v75-one.json"
            doc=record(1,-6)
            doc["arms"]["CHALL"]["log"]*=2
            p.write_text(json.dumps(doc),encoding="utf8")
            lib=library()
            m=dict(op="REVISE",target_id="L2_001",revised_card=dict(title="修正比较",cluster="drift",
                misconception_signal="比较基准不明", diagnostic_probe="指出原句中的参照对象再比较",invariant="要按同一基准比较"))
            with patch.object(ag,"_sanitized_mutations",return_value=[m]):
                cand,pending=ag.ExperienceEvolverAgent().propose_challenger(lib,d)
            self.assertEqual(cand.meta["repair_queue"]["L2"],["L2_001"])
            self.assertEqual(len(pending),1)
            self.assertEqual(cand.by_id("L2_001")["cluster"],"reference_quantity")
            out,_,rolled=ag.ChampionChallengerGateAgent().judge_challenger(lib,cand,d)
            self.assertEqual(len(rolled),1)
            self.assertEqual(out.by_id("L2_001"),lib.by_id("L2_001"))
            self.assertEqual(len(out.meta["mutation_audit"]),1)


if __name__=="__main__":
    unittest.main()
