"""Run a paired dev subset or summarize an existing paired run. Outputs aggregate metrics only."""
import argparse
import collections
import json
import math
import os
import statistics
from pathlib import Path

FULL, ONLY = "TIDE-v8", "TIDE-v8_l1_only"
STAGES = ["first","new_or_transfer","consolidate","review","relearn"]


def inspect_pair(docs):
    groups = collections.defaultdict(list)
    stages = {a:{k:[] for k in STAGES} for a in [FULL,ONLY]}
    reasons = collections.Counter()
    diagnostic = collections.Counter()
    students = []
    for doc in docs:
        f,l = (doc["arms"][a] for a in (FULL,ONLY))
        students.append(float(f["lo"])-float(l["lo"]))
        ref = {v["pos"]:v for v in l["visits"]}
        if [v["pos"] for v in f["visits"]] != list(ref):
            raise ValueError("unaligned visits")
        exposed = False
        diverged = False
        for v in f["visits"]:
            pos = v["pos"]
            r = ref[pos]
            for key,h in [(FULL,v),(ONLY,r)]:
                stage = h["stage"] if h["stage"] not in ("transfer","new_skill") else "new_or_transfer"
                stages[key][stage].append(float(h["outcome"]))
            fl,ll = [[e for e in a["log"] if e["pos"]==pos] for a in [f,l]]
            if len(fl)!=v["rounds"] or len(ll)!=r["rounds"]:
                raise ValueError("missing turn logs for paired analysis")
            if any(x.get("l2_id") not in ("NONE",None,"") for x in ll):
                raise ValueError("L2 leaked into L1-only")
            ids = [x["l2_id"] for x in fl if x.get("l2_id") not in (None,"NONE","")]
            diagnostic["repeat_card_turns"] += len(ids)-len(set(ids))
            reasons.update(e.get("l2_status","legacy") for e in fl)
            diff=float(v["outcome"])-float(r["outcome"])
            label = "active" if ids else "inactive_after_prior" if exposed else "inactive_never_yet"
            groups[label].append(diff)
            if not exposed:
                ft,lt = (a["transcripts"][str(pos)] for a in [f,l])
                for j,(x,y) in enumerate(zip(fl,ll)):
                    if not diverged:
                        reason = None
                        if ft[:2*j+1]!=lt[:2*j+1]:
                            reason="visible_dialogue"
                        elif x.get("base_input_sha256")!=y.get("base_input_sha256"):
                            reason="base_prompt"
                        elif x.get("base_instruction",x["instruction"])!=y.get("base_instruction",y["instruction"]):
                            if "base_instruction" in x or x.get("l2_id")=="NONE":
                                reason="base_instruction"
                        if reason:
                            diverged=True
                            diagnostic["first_divergence_"+reason]+=1
                    if x.get("l2_id") not in (None,"NONE",""):
                        break
                if not ids and not diverged and (ft!=lt or len(fl)!=len(ll) or abs(diff)>1e-7):
                    diagnostic["first_divergence_other"]+=1
                    diverged=True
            exposed |= bool(ids)
        diagnostic["students_ever_l2"]+=int(exposed)
    mean=lambda xs: round(statistics.mean(xs),4) if xs else None
    totals = {a:{s:dict(n=len(xs),mean=mean(xs)) for s,xs in buckets.items()} for a,buckets in stages.items()}
    complete = all(all(b.values()) for b in stages.values())
    macro = {a:statistics.mean(statistics.mean(xs) for xs in buckets.values()) if complete else None
             for a,buckets in stages.items()}
    return dict(students=len(docs),visits=sum(map(len,groups.values())),stages=totals,
                macro5_full_minus_l1=round(macro[FULL]-macro[ONLY],4) if complete else None,
                student_mean_full_minus_l1=mean(students),student_wins=sum(x>0 for x in students),
                full_visit_groups={k:dict(n=len(groups[k]),mean_delta=mean(groups[k])) for k in
                ("active","inactive_after_prior","inactive_never_yet")},l2_decisions=dict(reasons),
                diagnostics=dict(diagnostic))


def summarize(folder):
    docs=[json.loads(p.read_text(encoding="utf8")) for p in sorted(folder.glob("v7*.json"))]
    if not docs:
        raise ValueError("no paired trajectories")
    result=inspect_pair(docs)
    path=folder/"report_v8.json"
    if path.exists():
        report=json.loads(path.read_text(encoding="utf8"))
        k=FULL+"_vs_"+ONLY
        result["student_pair_report"]=report.get("paired",{}).get(k)
        result["macro_pair_report"]=report.get("macro_5stage",{}).get("paired",{}).get(k) if result["macro5_full_minus_l1"] is not None else None
        result["unfin_pct"]={a:report["paper_lo_table"][a]["unfin_rate"] for a in [FULL,ONLY]}
    manifest=folder/"manifest.json"
    if manifest.exists():
        extra=json.loads(manifest.read_text(encoding="utf8")).get("extra",{})
        if extra.get("n",len(docs)) != len(docs):
            raise ValueError("partial results, refuses to report")
        result["implementation"]=extra.get("implementation_sha256")
        result["pool"]=extra.get("card_pool_sha256")
    def finite(x):
        if isinstance(x,float) and not math.isfinite(x):return None
        if isinstance(x,dict):return {k:finite(v) for k,v in x.items()}
        if isinstance(x,list):return [finite(v) for v in x]
        return x
    target=folder/"share_summary.json"
    target.write_text(json.dumps(finite(result),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    print(target)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--summarize",type=Path,help="paired run directory, no model calls")
    parser.add_argument("--lib",type=Path)
    parser.add_argument("--n",default=5,type=int)
    parser.add_argument("--offset",default=0,type=int)
    parser.add_argument("--out",default="pck_dev5")
    args=parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
    else:
        if not args.lib or not args.lib.is_file() or args.n<1 or args.offset<0:
            parser.error("provide a readable --lib, positive --n and nonnegative --offset")
        if not all(os.environ.get(k) for k in ("LLM_APP_ID","LLM_API_KEY")):
            parser.error("default v75_fast backend requires LLM_APP_ID and LLM_API_KEY")
        from tide_v81 import build_v8 as b
        lib=json.loads(args.lib.read_text(encoding="utf8"))
        if not lib.get("meta",{}).get("frozen") or not all(any(c["status"]=="accepted" and c["layer"]==lay
                for c in lib["cards"]) for lay in ["strategy","pck"]):
            parser.error("expected frozen L1 and L2 cards")
        if args.offset+args.n>len(b.D75.load_v75("dev")):
            parser.error("requested subset exceeds dev")
        b.main(["eval","--lib",str(args.lib),"--split","dev","--n",str(args.n),"--offset",str(args.offset),
                "--arms",FULL+","+ONLY,"--out",args.out,"--workers","2","--cap","6"])
        summarize(b.RUNS_V8/args.out)
