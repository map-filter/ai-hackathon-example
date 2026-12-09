"""Генератор синтетики chemistry+informatics. Запуск из корня репо: python3 synth/cheminf/build.py"""
import csv, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from app.leak import leaks_answer
import chem, inf

COLS = ['id', 'subject', 'level', 'topic', 'language', 'task', 'correct_answer', 'student_answer', 'is_correct', 'error_type', 'ref_diagnosis', 'ref_hints', 'ref_check']
OUT = os.path.join(ROOT, 'data', 'synth', 'cheminf.csv')
COUNTS = [19, 19, 19, 19, 19, 19, 18, 18]
KK_LETTERS = set('әіңғүұқөһӘІҢҒҮҰҚӨҺ')

def alt(c, rng):
    if rng.random() < .25:
        if ',' in c: return c.replace(',', '.')
        if c.startswith('+'): return c[1:]
    return c

def build():
    rng = random.Random(20261209)
    rows = []; seen = set(); stats = {'retries': 0}
    for subject, topics in (('chemistry', chem.TOPICS), ('informatics', inf.TOPICS)):
        for ti, (tname, gen, txt) in enumerate(topics):
            n = COUNTS[ti]
            kk_n = n // 2 + (1 if (ti % 2 == 1 and n % 2) else 0)
            langs = ['kk'] * kk_n + ['ru'] * (n - kk_n)
            # 3 верных на язык
            flags = {}
            for lang in ('ru', 'kk'):
                cnt = langs.count(lang)
                flags[lang] = [True] * 3 + [False] * (cnt - 3)
                rng.shuffle(flags[lang])
            for lang in langs:
                want_true = flags[lang].pop()
                for attempt in range(500):
                    r = gen(rng, lang)
                    if r['task'] in seen: stats['retries'] += 1; continue
                    c = r['correct']
                    if want_true:
                        d, h, ch = txt['ok'][lang]
                        stu, ok, et = alt(c, rng), True, ''
                    else:
                        cands = [k for k, v in r['errors'].items() if v and v != c and k in txt]
                        rng.shuffle(cands)
                        pick = None
                        for k in cands:
                            d, h, ch = txt[k][lang]
                            if not leaks_answer(' '.join([d] + h + [ch]), c, r['task']):
                                pick = k; break
                        if pick is None: stats['retries'] += 1; continue
                        stu, ok, et = r['errors'][pick], False, pick
                    seen.add(r['task'])
                    level = 'старшая школа' if rng.random() < .6 else 'вуз'
                    rows.append(dict(subject=subject, level=level, topic=tname, language=lang, task=r['task'], correct_answer=c, student_answer=stu,
                                     is_correct='true' if ok else 'false', error_type=et, ref_diagnosis=d, ref_hints=' | '.join(h), ref_check=ch))
                    break
                else:
                    raise RuntimeError(f'не удалось сгенерировать {tname} {lang}')
    rng.shuffle(rows)
    for i, r in enumerate(rows): r['id'] = 200001 + i
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    return rows, stats

if __name__ == '__main__':
    rows, st = build()
    print(len(rows), 'rows', st)
