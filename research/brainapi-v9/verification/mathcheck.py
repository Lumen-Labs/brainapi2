"""Conservative checks on visible prose. No answer database or executable expressions."""

import re
from decimal import Decimal as D
from decimal import DecimalException, localcontext

_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
_VAL = rf"[$€£]?\s*(?:{_NUM})(?:\s*%)?"
_TOKEN = re.compile(rf"{_VAL}|[()+*/-]")
_EQ = re.compile(rf"(?:[=≈]|\bequals\b)\s*([+-]?\s*{_VAL})(?!\d|[.,]\d)", re.IGNORECASE)
_REF = re.compile(r"\[(\d+(?:\s*[,;–-]\s*\d+)*)\]")
_MAP = str.maketrans({"×": "*", "·": "*", "÷": "/", "−": "-", "％": "%"})


def _refs(text):
    return {i for group in _REF.findall(text) for i in re.findall(r"\d+", group) if i in ("1", "2")}


def _value(s):
    return D(re.sub(r"[$€£,\s%]", "", s))


def _calc(tokens):
    """Bounded grammar of signed literals, four operations and parentheses."""
    i = count = 0

    def parse(priority=0):
        nonlocal i, count
        sign = 1
        if tokens[i] in ("+", "-"):
            sign = -1 if tokens[i] == "-" else 1
            i += 1
        token = tokens[i]
        i += 1
        if token == "(":
            x = parse()
            if tokens[i] != ")":
                raise ValueError
            i += 1
        else:
            x = _value(token)
            if token.endswith("%"):
                x /= 100
        x *= sign
        while i < len(tokens):
            op = tokens[i]
            p = 2 if op in ("*", "/") else 1 if op in ("+", "-") else 0
            if p <= priority:
                break
            count += 1
            i += 1
            y = parse(p)
            if op == "+":
                x += y
            elif op == "-":
                x -= y
            elif op == "*":
                x *= y
            else:
                x /= y
        return x

    x = parse()
    if i != len(tokens) or not count:
        raise ValueError
    return x


def _equations(text):
    # Skip ambiguous boundaries, unsupported operations, and right-hand expressions.
    s = text[:160000].translate(_MAP)
    s = re.sub(r"(?<=\d)[\u202f\u00a0](?=\d{3}\b)", "", s)
    s = re.sub(r"(?<=[\d)%])\s*[xX]\s*(?=[$€£(\d])", "*", s)
    for m in _EQ.finditer(s):
        if re.match(r"\s*(?:[*^/]|[+-]\s*[$€£(\d])", s[m.end() :]):
            continue
        left = s[max(0, m.start() - 220) : m.start()].strip()
        match = re.search(r"[$€£\d\s.,%()+*/-]+$", left)
        if not match or len(match[0]) >= 218:
            continue
        expr = re.sub(r"^[.,]\s+", "", match[0].strip())
        if match.start() and left[match.start() - 1] in "^*/":
            continue
        if expr.startswith("(") and expr.count("(") == expr.count(")") + 1:
            expr = expr[1:]
        compact = re.sub(r"\s+", "", expr)
        tokens = [x.strip() for x in _TOKEN.findall(expr)]
        if len(tokens) > 40 or re.sub(r"\s+", "", "".join(tokens)) != compact:
            continue
        if re.fullmatch(r"\d{4}-\d{2,4}", compact):
            continue
        rhs = m[1].strip()
        if len(rhs) > 48:
            continue
        try:
            with localcontext() as ctx:
                ctx.prec = 36
                x = _calc(tokens)
                y = _value(rhs)
                unit = re.match(r"\s*(?:percent(?:age points?)?|pp)\b", s[m.end() :], re.IGNORECASE)
                if (
                    (rhs.endswith("%") or unit)
                    and ("/" in expr or "%" in expr)
                    and not re.search(r"(?:^|\()100(?:\.0+)?\*|\*100(?:\.0+)?\)*$", compact)
                ):
                    x *= 100
                eps = D("0.5").scaleb(y.as_tuple().exponent) + D("1e-20")
                if m[0].startswith("≈"):
                    eps = max(eps, abs(x) * D(".005"))
                if x.is_finite() and abs(x) < D("1e22"):
                    yield compact, rhs, x, abs(x - y) <= eps
        except (IndexError, ValueError, DecimalException):
            continue


def inspect_text(domain, text, material, limit=330):
    issues = []
    trace = []
    if domain == "research":
        words = len(text.split())
        trace.append(f"{words}/{limit} words")
        if words > limit:
            issues.append(
                {
                    "code": "word_limit",
                    "detail": f"{words} words exceeds {limit}.",
                    "severity": "error",
                }
            )
        required = _refs(material)
        missing = sorted(required - _refs(text))
        trace.append(
            f"{len(required) - len(missing)}/{len(required)} supplied source labels present"
        )
        if missing:
            issues.append(
                {
                    "code": "citation",
                    "detail": "Missing source label(s) "
                    + ", ".join("[" + i + "]" for i in missing),
                    "severity": "error",
                }
            )
    n = bad = 0
    for expr, rhs, x, ok in _equations(text):
        n += 1
        if not ok:
            bad += 1
            if bad <= 5:
                issues.append(
                    {
                        "code": "arithmetic",
                        "severity": "warning",
                        "detail": f"{expr} = {rhs} needs review. The displayed operands give {x:.10g} in the inferred units. Check units and rounding.",
                    }
                )
    trace.append(
        f"{n} explicit numeric equalities checked, {bad} possible inconsistencies. Implicit claims and source support require review."
    )
    return {"issues": issues, "evidence": ". ".join(trace)}
