import csv, re, sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from app.leak import leaks_answer
p = os.path.join(os.path.dirname(__file__), "..", "..", "data", "synth", "mathphys.csv")
rows = list(csv.DictReader(open(p, encoding="utf-8")))
train = list(csv.DictReader(open(os.path.join(os.path.dirname(p), "..", "train.csv"), encoding="utf-8")))
assert list(rows[0].keys()) == list(train[0].keys())
KZ = re.compile("[әіңғүұқөһӘІҢҒҮҰҚӨҺ]")
leaks = badsteps = badlang = dash = same = 0
for r in rows:
    txt = " ".join([r["ref_diagnosis"], r["ref_hints"], r["ref_check"]])
    if r["is_correct"] == "false" and leaks_answer(txt, r["correct_answer"], r["task"]): leaks += 1
    if not 2 <= len(r["ref_hints"].split(" | ")) <= 4: badsteps += 1
    kz = bool(KZ.search(r["task"] + txt))
    if (r["language"] == "kk") != kz: badlang += 1
    if "—" in txt + r["task"]: dash += 1
    if r["is_correct"] == "false" and r["student_answer"] == r["correct_answer"]: same += 1
print("rows", len(rows), "leaks", leaks, "badsteps", badsteps, "badlang", badlang, "emdash", dash, "wrong==correct", same)
print(collections.Counter((r["subject"], r["language"], r["is_correct"]) for r in rows))
print(collections.Counter(r["topic"] for r in rows))
print("false share", sum(r["is_correct"] == "false" for r in rows) / len(rows))
print("dup tasks", len(rows) - len({r["task"] for r in rows}))
