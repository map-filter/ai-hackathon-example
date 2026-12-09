from decimal import Decimal, ROUND_HALF_UP

def rnd(x, nd=0):
    q = Decimal(1).scaleb(-nd)
    d = Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP) if not isinstance(x, Decimal) else x.quantize(q, rounding=ROUND_HALF_UP)
    s = format(d, 'f')
    if '.' in s:
        s = s.rstrip('0').rstrip('.')
    if s == '-0':
        s = '0'
    return s.replace('.', ',')

def rr(x, nd=0):
    """round via repr of float (avoid binary noise)"""
    return rnd(Decimal(repr(round(float(x), 9))), nd)

ROUND_RU = {0: 'до целых', 1: 'до десятых', 2: 'до сотых', 3: 'до тысячных'}
ROUND_KK = {0: 'бүтін санға дейін', 1: 'ондыққа дейін', 2: 'жүздікке дейін', 3: 'мыңдыққа дейін'}
def ask_round(lang, nd):
    if lang == 'ru':
        return 'Ответ округлите ' + ROUND_RU[nd] + '.'
    return 'Жауабын ' + ROUND_KK[nd] + ' дөңгелектеңіз.'

def sub(n):
    return str(n).translate(str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉'))
