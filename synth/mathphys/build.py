import csv, random, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from synth.mathphys import topics as t
from app.leak import leaks_answer

COLS = ["id","subject","level","topic","language","task","correct_answer","student_answer","is_correct","error_type","ref_diagnosis","ref_hints","ref_check"]
PLAN = [("math", t.arith, "арифметическая прогрессия", 19, 19), ("math", t.quad, "квадратное неравенство", 19, 19),
        ("math", t.tangent, "касательная к графику функции", 19, 18), ("math", t.vectors, "скалярное произведение векторов", 18, 19),
        ("physics", t.ohm, "закон Ома для полной цепи", 19, 19), ("physics", t.newton, "второй закон Ньютона с трением", 19, 19),
        ("physics", t.pendulum, "математический маятник", 19, 18), ("physics", t.lorentz, "сила Лоренца", 18, 19)]


def altform(c, rng):
    if "," in c and rng.random() < 0.3:
        return c.replace(",", ".")
    return c


def f(s):
    return s.replace("—", "-")


def main():
    rng = random.Random(20261209)
    rows = []; nid = 100001; seen = set()
    for subj, gen, topic, nkk, nru in PLAN:
        for lang, n in (("kk", nkk), ("ru", nru)):
            nfalse = round(n * 0.7)
            flags = [False] * nfalse + [True] * (n - nfalse); rng.shuffle(flags)
            k = 0
            for ok in flags:
                for _ in range(200):
                    d = gen(rng, lang)
                    if d["task"] in seen: continue
                    if ok:
                        diag, hints, check = d["ok"]; et = ""; stud = altform(d["correct"], rng)
                    else:
                        errs = [e for e in d["errs"] if t.fmt(e[1]) != d["correct"] and not isinstance(e[1], str)] if False else d["errs"]
                        e = errs[k % len(errs)]; k += 1
                        stud = e[1] if isinstance(e[1], str) else t.fmt(e[1])
                        if stud == d["correct"]: k += 0; continue
                        et, diag, hints, check = e[0], e[2], e[3], e[4]
                        if leaks_answer(" ".join([diag] + hints + [check]), d["correct"], d["task"]): continue
                    break
                else:
                    raise RuntimeError(topic)
                seen.add(d["task"])
                rows.append(dict(id=nid, subject=subj, level=d["level"], topic=topic, language=lang, task=d["task"],
                                 correct_answer=d["correct"], student_answer=stud, is_correct="true" if ok else "false",
                                 error_type=et, ref_diagnosis=f(diag), ref_hints=" | ".join(f(h) for h in hints), ref_check=f(check)))
                nid += 1
    rng.shuffle(rows)
    for i, r in enumerate(rows): r["id"] = 100001 + i
    out = os.path.join(os.path.dirname(__file__), "..", "..", "data", "synth", "mathphys.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(rows)
    print(len(rows))

main()
