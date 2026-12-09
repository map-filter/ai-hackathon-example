"""Независимая проверка data/synth/cheminf.csv.
Параметры берутся ПАРСИНГОМ текста задачи (не из генератора), correct_answer и student_answer
пересчитываются другой реализацией (Fraction, перебор, exec/ast). Запуск из корня репо:
    python3 synth/cheminf/verify.py
"""
import ast, csv, itertools, math, os, re, sys
from collections import Counter
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
from app.leak import leaks_answer

SUBD = str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789')
def num(s): return Fraction(s.replace(',', '.'))
def fmt(x, nd):
    """Fraction -> строка с запятой, округление half-up, без хвостовых нулей"""
    x = Fraction(x)
    q = Decimal(x.numerator) / Decimal(x.denominator) if False else None
    scaled = x * 10 ** nd
    r = (abs(scaled) + Fraction(1, 2)).__floor__()
    if scaled < 0: r = -r
    sign = '-' if r < 0 else ''
    r = abs(r); s = str(r).rjust(nd + 1, '0')
    ip, fp = (s[:-nd], s[-nd:]) if nd else (s, '')
    fp = fp.rstrip('0')
    out = sign + ip + (',' + fp if fp else '')
    return '0' if out == '-0' else out
def decimals_asked(task):
    for pat, nd in [(r'до целых|бүтін санға дейін', 0), (r'до десятых|ондыққа дейін', 1), (r'до сотых|жүздікке дейін', 2), (r'до тысячных|мыңдыққа дейін', 3)]:
        if re.search(pat, task): return nd
    return None
AM = {'H': 1, 'He': 4, 'C': 12, 'N': 14, 'O': 16, 'Ne': 20, 'S': 32, 'Ar': 40}
def mass_of(f):
    f = f.translate(SUBD); return sum(AM[e] * int(n or 1) for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', f))

# ---- темы: каждая функция (task) -> (correct_str, {error: student_str}, nd_round или None)
def v_molar(t):
    m = num(re.search(r'([\d,]+) г', t).group(1)); M = num(re.search(r'M = ([\d,]+) г/моль', t).group(1)); V = int(re.search(r'(\d+) мл', t).group(1))
    c = m / M / Fraction(V, 1000)
    n = m / M
    return fmt(c, 2), dict(ml_not_converted=fmt(n / V, 5), no_molar_mass=fmt(m * 1000 / V, 2), inverted=fmt(Fraction(V, 1000) / n, 2)), 2
def parse_eq(eq):
    left, right = eq.split('→'); L = [x.strip() for x in left.split(' + ')]; R = [x.strip() for x in right.split(' + ')]
    def co(term):
        m = re.match(r'(\d*)(.*)', term); return int(m.group(1) or 1), m.group(2)
    return {co(x)[1]: co(x)[0] for x in L}, {co(x)[1]: co(x)[0] for x in R}
def v_yield(t):
    eq = re.match(r'(.+?)(?: реакциясы|\.)', t).group(1)
    L, R = parse_eq(eq)
    mm = re.search(r'([\d,]+) г (\S+?)(?:-тен|-ден|-нан|-нен)? .*?([\d,]+) г (\S+?)(?: алынды|\.| получили)', t) 
    if t.startswith(eq + '.'):
        m_, mp_ = re.search(r'Из ([\d,]+) г (\S+) получили ([\d,]+) г (\S+?)\.\s', t).group(1, 3); Rn, Pn = re.search(r'Из [\d,]+ г (\S+) получили [\d,]+ г (\S+?)\.\s', t).groups()
    else:
        mt = re.search(r'([\d,]+) г (\S+?)-(?:тен|ден|нан|нен) ([\d,]+) г (\S+) алынды', t); m_, Rn, mp_, Pn = mt.groups()
    m = num(m_); mp = num(mp_)
    MR = num(re.search(r'M\(' + re.escape(Rn) + r'\) = ([\d,]+)', t).group(1)); MP = num(re.search(r'M\(' + re.escape(Pn) + r'\) = ([\d,]+)', t).group(1))
    cr = L[Rn]; cp = R[Pn]
    th = m / MR * Fraction(cp, cr) * MP
    return fmt(mp / th * 100, 1), dict(yield_ignore_coef=fmt(mp / (m / MR * MP) * 100, 1), yield_inverted=fmt(th / mp * 100, 1), yield_no_theory=fmt(mp / m * 100, 1)), 1

KNOWN = {'K': 1, 'Na': 1, 'H': 1, 'Ca': 2, 'Mg': 2, 'Ba': 2, 'Al': 3, 'O': -2}
ELEM = {'хрома': 'Cr', 'хромның': 'Cr', 'серы': 'S', 'күкірттің': 'S', 'фосфора': 'P', 'фосфордың': 'P', 'хлора': 'Cl', 'хлордың': 'Cl', 'азота': 'N', 'азоттың': 'N', 'марганца': 'Mn', 'марганецтің': 'Mn', 'железа': 'Fe', 'темірдің': 'Fe'}
def atoms(f, ignore_outer=False):
    f = f.translate(SUBD); cnt = Counter()
    def parse(s, mult):
        i = 0
        while i < len(s):
            if s[i] == '(':
                j = s.index(')', i); k = j + 1; d = ''
                while k < len(s) and s[k].isdigit(): d += s[k]; k += 1
                parse(s[i + 1:j], mult * (1 if ignore_outer else int(d or 1))); i = k
            else:
                m = re.match(r'([A-Z][a-z]?)(\d*)', s[i:]); cnt[m.group(1)] += mult * int(m.group(2) or 1); i += len(m.group(0))
    parse(f, 1); return cnt
def solve_ox(f, target, ignore_outer=False, ignore_count=False):
    c = atoms(f, ignore_outer); known = sum(KNOWN.get(e, 0) * n for e, n in c.items() if e != target)
    for e in c:
        if e not in KNOWN and e != target: known += 6 * c[e]   # S в сульфатах +6
    k = 1 if ignore_count else c[target]
    return Fraction(-known, k)
def sg(x): x = int(x); return ('+' if x > 0 else '') + str(x)
def v_ox(t):
    f = re.search(r'([A-Z][A-Za-z₀-₉()]*[₀-₉)]?|H[₀-₉]*[A-Z][A-Za-z₀-₉]*)', t.split('соединении ')[-1] if 'соединении' in t else t).group(1)
    f = re.search(r'(K₂Cr₂O₇|Na₂S₂O₃|Al₂\(SO₄\)₃|Ca₃\(PO₄\)₂|Ca\(ClO₃\)₂|Mg\(NO₃\)₂|Ba\(MnO₄\)₂|KMnO₄|K₂MnO₄|H₃PO₄|H₂SO₃|HNO₂|Cr₂\(SO₄\)₃|Fe₂\(SO₄\)₃|Fe₂O₃|Mn₂O₇)', t).group(1)
    word = [w for w in ELEM if re.search(r'\b' + w + r'\b', t)][0]; tg = ELEM[word]
    x = solve_ox(f, tg)
    errs = dict(ox_sign=sg(-x), ox_no_index=sg(solve_ox(f, tg, ignore_count=True) * -1 * -1 if False else -(-solve_ox(f, tg, ignore_count=True))),
                ox_bracket=sg(solve_ox(f, tg, ignore_outer=True)))
    return sg(x), errs, None
def v_dens(t):
    if 'Газовая' in t:
        p, a, q, b = re.search(r'(\d+)% (\S+) и (\d+)% (\S+) по объёму', t).groups()
    else:
        p, a, q, b = re.search(r'(\d+)%-ы (\S+), (\d+)%-ы (\S+)\.', t).groups()
    p = int(p); q = int(q); Ma = mass_of(a); Mb = mass_of(b); assert p + q == 100
    M = Fraction(Ma * p + Mb * q, 100); H2 = mass_of('H₂')
    return fmt(M / H2, 2), dict(dens_no_half=fmt(M, 2), dens_simple_mean=fmt(Fraction(Ma + Mb, 2) / H2, 2), dens_swapped_fractions=fmt(Fraction(Ma * q + Mb * p, 100) / H2, 2)), 2
def v_therm(t):
    eq, Q = re.search(r': (.+?→.+?) (\d+) кДж', t).groups(); Q = int(Q)
    m_, s, M_ = re.search(r'([\d,]+) г (\S+) \(M = ([\d,]+) г/моль\)', t).groups(); m = num(m_); M = num(M_)
    L, _ = parse_eq(eq.rsplit(' + ', 1)[0] if False else eq)  # правая часть заканчивается теплотой? её в eq нет: ' кДж' отрезан
    c = L[s]; n = m / M
    return fmt(n * Fraction(Q, c), 0), dict(therm_ignore_coef=fmt(n * Q, 0), therm_no_molar_mass=fmt(m * Fraction(Q, c), 0), therm_inverted=fmt(M / m * Fraction(Q, c), 0)), 0
def v_mix(t):
    m1, w1, m2, w2 = [int(x) for x in re.findall(r'\d+', t)[:4]]
    s = Fraction(m1 * w1 + m2 * w2, 100)
    return fmt(s / (m1 + m2) * 100, 1), dict(mix_arith_mean=fmt(Fraction(w1 + w2, 2), 1), mix_wrong_denominator=fmt(s / m1 * 100, 1), mix_sum_percent=fmt(s, 1)), 1
UNP = {'B': (1, 3, 1), 'C': (2, 4, 0), 'N': (3, 5, 1), 'O': (2, 6, 0), 'F': (1, 7, 1), 'Na': (1, 1, 1), 'Mg': (0, 2, 0), 'Al': (1, 3, 1), 'Si': (2, 4, 0), 'P': (3, 5, 1), 'S': (2, 6, 0), 'Cl': (1, 7, 1),
       'K': (1, 1, 1), 'Ca': (0, 2, 0), 'Sc': (1, 2, 1), 'Ti': (2, 2, 0), 'V': (3, 2, 1), 'Cr': (6, 1, 2), 'Mn': (5, 2, 1), 'Fe': (4, 2, 0), 'Co': (3, 2, 1), 'Ni': (2, 2, 0), 'Cu': (1, 1, 1), 'Ge': (2, 4, 0), 'As': (3, 5, 1), 'Se': (2, 6, 0)}
NOEXC = {'Cr': 4, 'Cu': 1}   # конфигурация без «провала»
def v_unp(t):
    s = re.search(r'(?:атомде|атоме|^)\s*([A-Z][a-z]?)\b', t)
    s = re.search(r'\b([A-Z][a-z]?)\b(?= \(|\s+атомының)', t).group(1)
    u, val, hund = UNP[s]
    return str(u), dict(unp_valence_count=str(val), unp_no_hund=str(hund), unp_no_exception=str(NOEXC.get(s, u))), None
def v_vh(t):
    ts = [int(x) for x in re.findall(r'(\d+) °C', t)]; t1, t2 = ts[0], ts[1]
    g = int(re.search(r'равен (\d+)', t).group(1)) if 'равен' in t else int(re.search(r'(\d+)-ке тең', t).group(1))
    steps = Fraction(t2 - t1, 10)
    if 'Во сколько раз' in t or 'неше есе' in t:
        k = Fraction(g) ** int(steps)
        errs = dict(vh_linear=str(g * int(steps)), vh_add=str(g + int(steps)))
        if g ** (t2 - t1) < 10 ** 7: errs['vh_no_div10'] = str(g ** (t2 - t1))
        return str(k), errs, None
    tm = int(re.search(r'за (\d+) мин|(\d+) мин ішінде', t).group(1) or re.search(r'(\d+) мин ішінде', t).group(1)) if True else 0
    k = Fraction(g) ** int(steps)
    return fmt(Fraction(tm) / k, 2), dict(vh_time_direction=fmt(tm * k, 2), vh_time_linear=fmt(Fraction(tm, g * int(steps)), 2)), 2

def v_base(t):
    m = re.search(r'число (\d+) из десятичной.*в (двоичную|восьмеричную)|(\d+) санын ондық санау жүйесінен (екілік|сегіздік)', t)
    hexs = lambda n: format(n, 'X')
    def b4(n):
        s = ''
        while n: s = str(n % 4) + s; n //= 4
        return s
    if m:
        n = int(m.group(1) or m.group(3)); tgt = m.group(2) or m.group(4)
        if tgt in ('двоичную', 'екілік'):
            c = bin(n)[2:]; errs = dict(base_reversed_remainders=c[::-1], base_dropped_top_digit=c[1:], base_wrong_system=oct(n)[2:])
            return c, errs, None
        c = oct(n)[2:]
        return c, dict(base_reversed_remainders=c[::-1], base_dropped_top_digit=c[1:], base_wrong_system=('BIN|HEX', bin(n)[2:], hexs(n))), None
    b = re.search(r'([01]+)₂', t).group(1); n = int(b, 2); c = oct(n)[2:]
    pad = b + '0' * (-len(b) % 3); left = ''.join(oct(int(pad[i:i + 3], 2))[2:] for i in range(0, len(pad), 3))
    return c, dict(base_group_from_left=left, base_bit_values=b4(n), base_reversed_remainders=c[::-1]), None
def v_logic(t):
    cl = re.findall(r'\(x(\d) (→|∨|≡) x(\d)\)', t); n = max(int(a) for a, _, _ in cl if True) if False else max(max(int(a), int(b)) for a, _, b in cl)
    f = {'→': lambda a, b: (not a) or b, '∨': lambda a, b: a or b, '≡': lambda a, b: a == b}
    good = 0
    for v in itertools.product((0, 1), repeat=n):
        if all(f[o](bool(v[int(a) - 1]), bool(v[int(b) - 1])) for a, o, b in cl): good += 1
    prod = 1
    for a, o, b in cl: prod *= sum(1 for x in (0, 1) for y in (0, 1) if f[o](bool(x), bool(y)))
    return str(good), dict(logic_all_sets=str(2 ** n), logic_independent_product=str(prod), logic_false_sets=str(2 ** n - good)), None
def v_sound(t):
    fq = int(re.search(r'(\d+) Гц', t).group(1)); d = int(re.search(r'(\d+) бит', t).group(1)); tm = int(re.search(r'(\d+) секунд', t).group(1))
    ch = 4 if ('четырёх' in t or 'төрт' in t) else 2 if 'стерео' in t else 1
    bits = fq * d * ch * tm
    return fmt(Fraction(bits, 8 * 1024), 0), dict(sound_no_channels=fmt(Fraction(bits // ch, 8 * 1024), 0), sound_bits_not_bytes=fmt(Fraction(bits, 1024), 0), sound_kilo_1000=fmt(Fraction(bits, 8000), 0)), 0
def v_rate(t):
    v = int(re.search(r'(\d+) Кбит/с', t).group(1))
    if 'Сколько секунд' in t or 'неше секунд' in t:
        S = int(re.search(r'(\d+) Кбайт', t).group(1))
        return fmt(Fraction(S * 8, v), 2), dict(rate_bits_bytes=fmt(Fraction(S, v), 2), rate_inverted=fmt(Fraction(v, S * 8), 2), rate_kilo_mix=fmt(Fraction(S * 1024 * 8, v * 1000), 2)), 2
    tm = int(re.search(r'за (\d+) секунд|(\d+) секундта', t).group(1) or re.search(r'(\d+) секундта', t).group(1))
    return fmt(Fraction(v * tm, 8), 1), dict(rate_forgot_div8=fmt(v * tm, 1), rate_mult8=fmt(v * tm * 8, 1), rate_per_second_only=fmt(Fraction(v, 8), 1)), 1
def v_gcd(t):
    a, b = [int(x) for x in re.findall(r'\d+', t)[:2]]
    x, y = a, b; steps = 0; rs = []
    while y:
        r = x % y; rs.append(r); steps += 1; x, y = y, r
    if 'Сколько делений' in t or 'неше' in t:
        return str(steps), dict(gcd_steps_minus_last=str(steps - 1), gcd_steps_value=str(x), gcd_steps_plus_one=str(steps + 1)), None
    # перебор делителей: независимый НОД
    g = max(d for d in range(1, min(a, b) + 1) if a % d == 0 and b % d == 0)
    assert g == x
    lcm = min(k for k in range(max(a, b), a * b + 1, max(a, b)) if k % a == 0 and k % b == 0)
    return str(g), dict(gcd_lcm=str(lcm), gcd_first_remainder=str(a % b), gcd_difference=str(a - b)), None
class _Swap(ast.NodeTransformer):
    def __init__(self, mode): self.mode = mode
    def visit_BinOp(self, n):
        self.generic_visit(n)
        if isinstance(n.op, ast.FloorDiv) and self.mode in ('trunc', 'swap'):
            if self.mode == 'trunc': return ast.Call(ast.Name('TD', ast.Load()), [n.left, n.right], [])
            return ast.BinOp(n.left, ast.Mod(), n.right)
        if isinstance(n.op, ast.Mod) and self.mode in ('trunc', 'swap', 'truncmod'):
            if self.mode in ('trunc', 'truncmod'): return ast.Call(ast.Name('TM', ast.Load()), [n.left, n.right], [])
            return ast.BinOp(n.left, ast.FloorDiv(), n.right)
        return n
def v_pyexpr(t):
    expr = re.search(r'print\((.+)\)', t).group(1)
    TD = lambda a, b: abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
    TM = lambda a, b: a - b * TD(a, b)
    def ev(mode):
        tree = ast.parse(expr, mode='eval')
        if mode: tree = ast.fix_missing_locations(_Swap(mode).visit(tree))
        return str(eval(compile(tree, '<e>', 'eval'), {'TD': TD, 'TM': TM, '__builtins__': {}}))
    return ev(None), dict(pyexpr_trunc_division=ev('trunc'), pyexpr_swapped_ops=ev('swap'), pyexpr_trunc_mod=ev('truncmod')), None
def v_pass(t):
    if re.search(r'Буквы могут повторяться|қайталана алады\. Неше', t) and 'заглавных' not in t and 'бас әріп' not in t:
        L, k = [int(x) for x in re.search(r'из (\d+) символов, каждый из которых одна из (\d+)', t).groups()] if 'символов' in t else [int(x) for x in re.search(r'(\d+) таңбадан тұрады, әр таңба (\d+)', t).groups()]
        c = sum(1 for _ in itertools.product(range(k), repeat=L)); perm = sum(1 for _ in itertools.permutations(range(k), L))
        return str(c), dict(pass_product=str(k * L), pass_swapped_base=str(L ** k), pass_no_repeat=str(perm)), None
    if 'заглавных' in t or 'бас әріп' in t:
        L, l = [int(x) for x in (re.search(r'из (\d+) символов.*?из (\d+) заглавных', t, re.S) or re.search(r'(\d+) таңбадан тұрады.*?Бірінші таңба (\d+) бас', t, re.S)).groups()]
        c = sum(1 for _ in itertools.product(range(l), *[range(10)] * (L - 1)))
        return str(c), dict(pass_sum_alphabet=str(sum(1 for _ in itertools.product(range(l + 10), repeat=L))) if (l + 10) ** L < 3e6 else str((l + 10) ** L), pass_sum_first=str(l + 10 * (L - 1)), pass_digits_only=str(sum(1 for _ in itertools.product(range(10), repeat=L)))), None
    if 'символов' in t and 'разных' in t:
        L, k = [int(x) for x in re.search(r'из (\d+) разных символов, выбранных из (\d+)', t).groups()]
    else:
        k, L = [int(x) for x in re.search(r'ішінен таңдалған (\d+) әртүрлі|Код (\d+) түрлі', t) .groups() if False] or [0, 0]
        mk = re.search(r'Код (\d+) түрлі цифр мен әріптің ішінен таңдалған (\d+) әртүрлі', t); k, L = int(mk.group(1)), int(mk.group(2))
    c = sum(1 for _ in itertools.permutations(range(k), L))
    errs = dict(pass_with_repeat=str(k ** L), pass_combinations=str(sum(1 for _ in itertools.combinations(range(k), L))))
    if k <= 8: errs['pass_factorial_all'] = str(math.factorial(k))
    return str(c), errs, None
def v_while(t):
    code = t.split('\n', 1)[1]
    def run(src):
        env = {}; out = []
        env['print'] = lambda *a: out.append(a[0]); exec(src, env); return out[0]
    p = int(re.search(r'a -= (\d+)', code).group(1)); q = int(re.search(r'b \+= (\d+)', code).group(1))
    a0 = int(re.search(r'a = (\d+)', code).group(1)); b0 = int(re.search(r'b = (\d+)', code).group(1))
    return str(run(code)), dict(while_nonstrict_condition=str(run(code.replace('a > b', 'a >= b'))), while_b_fixed=str(run(code.replace('    b += %d\n' % q, '').replace('while a > b', 'while a > %d' % b0))), while_floor_division=str((a0 - b0) // (p + q))), None

VER = {'молярная концентрация раствора': v_molar, 'выход продукта реакции': v_yield, 'степень окисления': v_ox, 'плотность смеси газов по водороду': v_dens,
       'тепловой эффект по термохимическому уравнению': v_therm, 'массовая доля вещества при смешивании растворов': v_mix, 'число неспаренных электронов': v_unp, 'правило Вант-Гоффа': v_vh,
       'перевод в двоичную и восьмеричную систему': v_base, 'количество решений логического выражения': v_logic, 'объём звукового файла': v_sound, 'скорость передачи данных': v_rate,
       'алгоритм Евклида, НОД': v_gcd, 'значение выражения с // и % в Python': v_pyexpr, 'пароли и размещения': v_pass, 'число итераций цикла while с двумя переменными': v_while}
UNITS = {'молярная концентрация раствора': ['моль/л'], 'выход продукта реакции': ['%', 'процент'], 'плотность смеси газов по водороду': ['водород', 'сутегі'], 'тепловой эффект по термохимическому уравнению': ['кДж'],
         'массовая доля вещества при смешивании растворов': ['%', 'процент'], 'объём звукового файла': ['Кбайт'], 'скорость передачи данных': ['Кбит/с']}
EXEMPT_ROUND = {'ml_not_converted'}   # намеренно без округления (ошибка единицы)
def same(a, b): return a.replace('.', ',').lstrip('+') == b.replace('.', ',').lstrip('+')

def main():
    rows = list(csv.DictReader(open(os.path.join(ROOT, 'data', 'synth', 'cheminf.csv'), encoding='utf-8')))
    bad = []; n_checked = 0; err_checked = 0
    KKL = set('әіңғүұқөһӘІҢҒҮҰҚӨҺ')
    for r in rows:
        rid = r['id']; t = r['task']; fn = VER[r['topic']]
        try:
            cor, errs, nd = fn(t)
        except Exception as e:
            bad.append((rid, 'parse', repr(e))); continue
        n_checked += 1
        if r['correct_answer'] != cor: bad.append((rid, 'correct', r['correct_answer'], cor))
        ask = decimals_asked(t)
        if nd is not None and ask != nd: bad.append((rid, 'round_phrase', ask, nd))
        if ask is not None:
            for val, nm in [(r['correct_answer'], 'correct')] + ([(r['student_answer'], 'student')] if r['is_correct'] == 'false' and r['error_type'] not in EXEMPT_ROUND else []):
                dec = len(val.split(',')[1]) if ',' in val else 0
                if dec > ask: bad.append((rid, 'decimals_' + nm, val, ask))
        for u in UNITS.get(r['topic'], []):
            if u not in t and not (u == 'водород' and 'водород' not in t and 'H' in t): pass
        if r['topic'] in UNITS and not any(u in t for u in UNITS[r['topic']]): bad.append((rid, 'unit_missing', UNITS[r['topic']]))
        if r['is_correct'] == 'true':
            if not same(r['student_answer'], cor): bad.append((rid, 'true_student', r['student_answer'], cor))
            if r['error_type']: bad.append((rid, 'true_has_error_type'))
        else:
            e = r['error_type']
            if e not in errs: bad.append((rid, 'unknown_error', e, list(errs)))
            else:
                exp = errs[e]; err_checked += 1
                ok = (r['student_answer'] in exp[1:]) if isinstance(exp, tuple) else r['student_answer'] == exp
                if not ok: bad.append((rid, 'student', e, r['student_answer'], exp))
            if r['student_answer'] == cor: bad.append((rid, 'student_equals_correct'))
            if leaks_answer(' '.join([r['ref_diagnosis'], r['ref_hints'], r['ref_check']]), r['correct_answer'], t): bad.append((rid, 'leak'))
        steps = r['ref_hints'].split(' | ')
        if not 2 <= len(steps) <= 4: bad.append((rid, 'steps', len(steps)))
        txt = ' '.join([t, r['ref_diagnosis'], r['ref_hints'], r['ref_check']])
        has_kk = any(ch in KKL for ch in txt)
        if (r['language'] == 'kk') != has_kk: bad.append((rid, 'lang', r['language']))
        if '—' in txt or '–' in txt: bad.append((rid, 'long_dash'))
        for col in r:
            if r[col] is None or (col not in ('error_type',) and r[col] == ''): bad.append((rid, 'empty', col))
    # сводка
    c = Counter((r['subject'], r['language'], r['is_correct']) for r in rows)
    print('rows', len(rows), 'parsed/recomputed', n_checked, 'student_error_rows_checked', err_checked)
    for k in sorted(c): print(' ', k, c[k])
    print('topics', Counter(r['topic'] for r in rows))
    print('false share', round(sum(r['is_correct'] == 'false' for r in rows) / len(rows), 3), '| kk', sum(r['language'] == 'kk' for r in rows))
    print('error_types', len(set(r['error_type'] for r in rows)))
    print('duplicates tasks', len(rows) - len(set(r['task'] for r in rows)), '| ids', rows[0]['id'], rows[-1]['id'])
    print('DISCREPANCIES:', len(bad))
    for b in bad[:30]: print('  ', b)
    return len(bad)
if __name__ == '__main__':
    sys.exit(1 if main() else 0)
