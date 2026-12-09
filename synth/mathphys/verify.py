"""Независимая проверка: correct_answer и student_answer пересчитываются из текста условия
(regex), без импорта topics.py. Перебор целых, численная производная, прямые формулы."""
import csv, math, os, re, collections
P = os.path.join(os.path.dirname(__file__), "..", "..", "data", "synth", "mathphys.csv")
rows = list(csv.DictReader(open(P, encoding="utf-8")))
g = 10


def num(s): return float(s.replace(",", ".").replace("−", "-"))
def fm(x, tol=0.0051): return x  # заглушка читаемости


def same(txt, val):
    """txt совпадает со значением val с точностью до округления до сотых"""
    return abs(num(txt) - val) <= 0.0051 + 1e-9


def poly_fn(expr):
    e = expr.replace("−", "-").replace("x²", "x**2")
    e = re.sub(r"(\d)x", r"\1*x", e); e = re.sub(r"-x", "-1*x", e) if False else e
    e = e.replace(" ", "")
    return lambda x: eval(e, {"x": x})


def ints_where(f, sign, lo, hi):
    ok = {"<": lambda v: v < 0, "≤": lambda v: v <= 0, "≥": lambda v: v >= 0, ">": lambda v: v > 0}[sign]
    return [x for x in range(lo, hi + 1) if ok(f(x))]


def expected(r):
    """возвращает (correct:float, {error_type: student:float})"""
    t = r["task"].replace("−", "-"); tp = r["topic"]
    if tp == "арифметическая прогрессия":
        a1, d = map(int, re.search(r"a₁ = (-?\d+), d = (-?\d+)", t).groups())
        n = int(re.search(r"(?:первых|Алғашқы) (\d+)", t).group(1))
        S = sum(a1 + i * d for i in range(n)); an = a1 + (n - 1) * d
        return S, {"index_shift_n_instead_of_n_minus_1": n * (2 * a1 + n * d) / 2,
                   "forgot_division_by_two": 2 * S, "sum_as_n_times_last_term": n * an}
    if tp == "квадратное неравенство":
        m = re.search(r"(x²[^<≤≥>?]*?) (<|≤|≥) 0", t)
        f = poly_fn(m.group(1)); sg = m.group(2)
        seg = re.search(r"\[-(\d+); (\d+)\]", t)
        lo, hi = (-int(seg.group(1)), int(seg.group(2))) if seg else (-300, 300)
        sol = len(ints_where(f, sg, lo, hi))
        roots = [x for x in range(-300, 301) if f(x) == 0]; r1, r2 = roots[0], roots[-1]
        if seg:
            return sol, {"solved_between_roots": len([x for x in range(lo, hi + 1) if f(x) < 0]), "roots_excluded_by_mistake": len([x for x in range(lo, hi + 1) if f(x) > 0])}
        other = "≤" if sg == "<" else "<"
        return sol, {"endpoint_strictness_ignored": len(ints_where(f, other, -300, 300)), "counted_difference_of_roots": r2 - r1}
    if tp == "касательная к графику функции":
        f = poly_fn(re.search(r"f\(x\) = (.+?) (?:проведена|функциясының)", t).group(1))
        x0 = int(re.search(r"x₀ = (-?\d+)", t).group(1)); h = 1e-4
        k = (f(x0 + h) - f(x0 - h)) / (2 * h); m = f(x0) - k * x0
        a_ = (f(1) + f(-1) - 2 * f(0)) / 2; b_ = (f(1) - f(-1)) / 2
        return m, {"value_instead_of_intercept": f(x0), "derivative_factor_lost": f(x0) - (a_ * x0 + b_) * x0, "sign_error_in_tangent_equation": f(x0) + k * x0}
    if tp == "скалярное произведение векторов":
        a = list(map(int, re.search(r"a = \((-?\d+); (-?\d+); (-?\d+)\)", t).groups()))
        b = re.search(r"b = \(m; (-?\d+); (-?\d+)\)", t).groups(); b = [int(b[0]), int(b[1])]
        # a·b = a0*m + a1*b0 + a2*b1 = 0, решаем перебором дробей по линейности
        c0 = a[1] * b[0] + a[2] * b[1]; m = -c0 / a[0]
        assert abs(a[0] * m + c0) < 1e-9
        return m, {"sign_lost_in_perpendicular_condition": c0 / a[0], "coordinate_missing_in_dot_product": -(a[1] * b[0]) / a[0], "parallel_condition_used": a[0] * b[0] / a[1]}
    if tp == "закон Ома для полной цепи":
        E = num(re.search(r"(?:ЭДС|ЭҚК-і) ([\d,]+) В", t).group(1)); rr = num(re.search(r"(?:сопротивлением|кедергісі) ([\d,]+) Ом", t).group(1))
        R = num((re.search(r"резистор ([\d,]+) Ом", t) or re.search(r"([\d,]+) Ом резисторға", t)).group(1))
        I = E / (R + rr)
        if "силу тока" in t or "ток күшін" in t:
            return I, {"internal_resistance_ignored": E / R, "resistances_subtracted": E / (R - rr), "emf_divided_by_internal_only": E / rr}
        return I * R, {"terminal_voltage_equals_emf": E, "voltage_on_internal_resistance": I * rr, "emf_times_r_over_sum_swapped": E * rr / (R + rr)}
    if tp == "второй закон Ньютона с трением":
        mu = num(re.search(r"(?:коэффициент трения|үйкеліс коэффициенті) ([\d,]+)", t).group(1))
        m = num(re.search(r"(?:массой|Массасы) ([\d,]+) кг", t).group(1))
        if "°" in t:
            al = math.radians(int(re.search(r"(\d+)°", t).group(1)))
            a = g * (math.sin(al) - mu * math.cos(al))
            return a, {"sin_cos_swapped_on_incline": g * (math.cos(al) - mu * math.sin(al)), "friction_sign_wrong_on_incline": g * (math.sin(al) + mu * math.cos(al)), "friction_ignored_on_incline": g * math.sin(al)}
        F = num(re.search(r"([\d,]+) Н", t).group(1))
        return (F - mu * m * g) / m, {"friction_not_divided_by_mass": F / m - mu * m * g, "friction_added_to_force": (F + mu * m * g) / m, "friction_ignored": F / m}
    if tp == "математический маятник":
        if "длиной" in t or "Ұзындығы" in t:
            l = num(re.search(r"(?:длиной|Ұзындығы) ([\d,]+) м", t).group(1))
            return 2 * math.pi * math.sqrt(l / g), {"forgot_factor_2pi_to_pi": math.pi * math.sqrt(l / g), "sqrt_missing_in_period": 2 * math.pi * l / g, "g_and_l_swapped_in_period": 2 * math.pi * math.sqrt(g / l)}
        Tp = num(re.search(r"(?:равен|периоды) ([\d,]+) с", t).group(1))
        return g * Tp ** 2 / (4 * math.pi ** 2), {"forgot_square_of_period": g * Tp / (4 * math.pi ** 2), "four_pi_squared_replaced_by_four_pi": g * Tp ** 2 / (4 * math.pi), "period_not_squared_and_no_pi": g * Tp ** 2}
    if tp == "сила Лоренца":
        v = num(re.search(r"([\d,]+) м/с", t).group(1)); B = re.search(r"([\d,]+) (мТл|Тл)", t); Bv = num(B.group(1)) * (1e-3 if B.group(2) == "мТл" else 1)
        q = re.search(r"([\d,]+) (мкКл|мКл)", t); qv = num(q.group(1)) * (1e-6 if q.group(2) == "мкКл" else 1e-3)
        if "°" in t:
            al = math.radians(int(re.search(r"(\d+)°", t).group(1))); nN = 1e-9
            return qv * v * Bv * math.sin(al) / nN, {"cos_instead_of_sin_in_lorentz": qv * v * Bv * math.cos(al) / nN, "angle_ignored_in_lorentz": qv * v * Bv / nN, "unit_prefix_error_in_lorentz": 1000 * qv * v * Bv * math.sin(al) / nN}
        m = num(re.search(r"([\d,]+) мг", t).group(1)) * 1e-6
        return m * v / (qv * Bv), {"mass_not_converted_mg": m * 1e3 * v / (qv * Bv), "velocity_squared_in_radius": m * v * v / (qv * Bv), "inverse_ratio_in_radius": qv * Bv / (m * v)}
    raise ValueError(tp)


bad = collections.Counter(); tot = collections.Counter()
for r in rows:
    c, errs = expected(r); tot[r["topic"]] += 1
    if not same(r["correct_answer"], c):
        bad[r["topic"]] += 1; print("CORRECT MISMATCH", r["id"], r["topic"], r["correct_answer"], "expected", c, r["task"][:90])
    if r["is_correct"] == "true":
        if not same(r["student_answer"], c): bad[r["topic"]] += 1; print("TRUE-STUDENT MISMATCH", r["id"], r["student_answer"], c)
    else:
        if r["error_type"] not in errs: bad[r["topic"]] += 1; print("UNKNOWN ERR", r["id"], r["error_type"]); continue
        if not same(r["student_answer"], errs[r["error_type"]]):
            bad[r["topic"]] += 1; print("STUDENT MISMATCH", r["id"], r["error_type"], r["student_answer"], "expected", errs[r["error_type"]])
        if same(r["student_answer"], c): bad[r["topic"]] += 1; print("STUDENT==CORRECT", r["id"])
print("rows", len(rows), "расхождений", sum(bad.values()), dict(bad))
print(dict(tot))
