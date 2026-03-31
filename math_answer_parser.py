#!/usr/bin/env python3
"""Math answer parser with robust extraction and equivalence checks.

The parser keeps a lightweight dependency footprint while handling common
benchmark answer formats:
- boxed answers
- final-answer phrases
- multiple-choice options
- unit-bearing numeric outputs
- symbolic/numeric equivalence where feasible
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        standard_transformations,
        parse_expr,
    )
except Exception:  # pragma: no cover - optional dependency
    sp = None
    implicit_multiplication_application = None
    standard_transformations = tuple()
    parse_expr = None


if implicit_multiplication_application is not None:
    _TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)
else:
    _TRANSFORMATIONS = standard_transformations


_ANSWER_TRIGGERS = (
    "final answer is",
    "the answer is",
    "answer is",
    "therefore",
    "thus",
    "hence",
)


_MC_OPTIONS = {"A", "B", "C", "D", "E"}


_UNIT_PATTERNS = (
    r"\\text\{[^{}]*\}",
    r"\\mathrm\{[^{}]*\}",
    r"\\operatorname\{[^{}]*\}",
    r"\b(?:miles?|mile|meters?|meter|cm|mm|km|kg|g|lbs?|hours?|minutes?|seconds?|sec)\b",
)


def _strip_string(text: str) -> str:
    text = str(text).strip()
    text = text.replace("\n", " ")
    text = text.replace("$", "")
    text = text.replace("\\$", "")
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\times", "*")
    text = text.replace("\\cdot", "*")
    text = text.replace("\"", "").replace("'", "")
    text = text.replace("%", "")
    text = text.replace(",", "")
    text = text.replace(" ", "")
    text = text.replace("\\pi", "pi")
    text = text.replace("π", "pi")
    text = text.replace("\\frac", "frac")
    text = text.replace("\\dfrac", "frac")
    text = text.replace("\\tfrac", "frac")
    text = text.replace("\\sqrt", "sqrt")
    text = text.replace("∞", "inf")
    text = text.replace("−", "-")
    text = text.replace("±", "+-")
    text = re.sub(r"\\!|\\,|\\;|\\:", "", text)
    return text


def _clean_units(text: str) -> str:
    out = str(text)
    for pattern in _UNIT_PATTERNS:
        out = re.sub(pattern, "", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _extract_boxed(text: str) -> str | None:
    idx = text.lower().rfind("boxed")
    if idx < 0:
        return None
    tail = text[idx + len("boxed"):].strip()
    if not tail:
        return None
    if tail[0] == "{":
        depth = 1
        out = []
        for ch in tail[1:]:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            out.append(ch)
        return "".join(out).strip()
    return tail.split("$")[0].strip()


def _clean_candidate(text: str) -> str:
    text = str(text).strip()
    text = text.replace("\\[", "").replace("\\]", "")
    text = text.replace("\\(", "(").replace("\\)", ")")
    text = text.replace("$", "")
    text = _clean_units(text)
    text = re.sub(r"^(?:final\s+answer|the\s+answer|answer|ans)\s*(?:is|:)?\s*", "", text, flags=re.IGNORECASE)
    text = text.strip().strip(".").strip()
    if text.startswith(":"):
        text = text[1:].strip()
    return text


def _split_top_level_commas(expr: str) -> list[str] | None:
    expr = expr.strip()
    if len(expr) < 2:
        return None
    if expr[0] not in "([{" or expr[-1] not in ")]}":
        return None

    inner = expr[1:-1]
    parts = []
    depth = 0
    current = []
    for ch in inner:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(depth - 1, 0)
        elif ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    parts.append("".join(current).strip())
    if len(parts) <= 1:
        return None
    return parts


def _strip_outer_wrapper(expr: str) -> str:
    expr = expr.strip()
    if len(expr) < 2:
        return expr
    pairs = {"(": ")", "[": "]", "{": "}"}
    open_ch = expr[0]
    close_ch = pairs.get(open_ch)
    if close_ch is None or expr[-1] != close_ch:
        return expr

    depth = 0
    for index, ch in enumerate(expr):
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0 and index != len(expr) - 1:
                return expr
    return expr[1:-1]


def _extract_multiple_choice(text: str) -> str | None:
    # Prefer explicit answer declarations.
    explicit = re.search(
        r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?\s*([A-E])\s*\)?",
        text,
        flags=re.IGNORECASE,
    )
    if explicit:
        return explicit.group(1).upper()

    # Fallback only for short snippets to avoid accidental matches in free-form math text.
    compact = text.strip()
    if len(compact) <= 12:
        matches = re.findall(r"\b([A-E])\b", compact.upper())
        if matches:
            return matches[-1]
    return None


def _extract_last_number(text: str) -> str | None:
    cleaned = text.replace(",", "")
    matches = re.findall(r"-?(?:\d+\.\d+|\d+|\.\d+)(?:\s*/\s*-?(?:\d+\.\d+|\d+|\.\d+))?", cleaned)
    if not matches:
        return None
    return matches[-1].replace(" ", "")


def _extract_by_trigger(text: str) -> str | None:
    lowered = text.lower()
    for trigger in _ANSWER_TRIGGERS:
        idx = lowered.rfind(trigger)
        if idx == -1:
            continue
        tail = text[idx + len(trigger):]
        tail = tail.split("\n", 1)[0].strip()
        tail = _clean_candidate(tail)
        if tail:
            return tail

    # Support forms like "Answer: 42" and "Ans: B".
    explicit = re.search(r"(?:^|\n)\s*(?:final\s+answer|the\s+answer|answer|ans)\s*:\s*(.+)", text, flags=re.IGNORECASE)
    if explicit:
        tail = _clean_candidate(explicit.group(1))
        if tail:
            return tail
    return None


def _unwrap_latex_answer(text: str) -> str:
    t = text.strip()
    if t.startswith("$") and t.endswith("$") and len(t) >= 2:
        return t[1:-1].strip()
    return t


def extract_answer(text: str) -> str:
    """Extract the final answer-like substring from a model response."""
    if text is None:
        return ""

    text = _clean_units(str(text).strip())

    mc = _extract_multiple_choice(text)
    if mc is not None and mc in _MC_OPTIONS:
        return mc

    boxed = _extract_boxed(text)
    if boxed:
        return _unwrap_latex_answer(_clean_candidate(boxed))

    by_trigger = _extract_by_trigger(text)
    if by_trigger:
        return _unwrap_latex_answer(by_trigger)

    # If the input already looks like a compact answer, preserve it.
    compact = _clean_candidate(text)
    if "\n" not in text and len(compact) <= 120:
        return _unwrap_latex_answer(compact)

    # Prefer the final equation-like fragment if present.
    eq_lines = [line.strip() for line in text.splitlines() if "=" in line]
    if eq_lines:
        rhs = eq_lines[-1].split("=")[-1].strip()
        rhs = _clean_candidate(rhs)
        return _unwrap_latex_answer(rhs)

    number = _extract_last_number(text)
    if number is not None:
        return number

    return _unwrap_latex_answer(text.strip())


def _to_sympy(expr: str):
    if sp is None or parse_expr is None:
        return None

    expr = _strip_string(_clean_units(expr))
    if not expr:
        return None

    expr = re.sub(r"frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", expr)
    expr = re.sub(r"sqrt\{([^{}]+)\}", r"sqrt((\1))", expr)
    expr = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", expr)
    expr = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt((\1))", expr)

    expr = expr.replace("^", "**")
    expr = expr.replace("{", "(").replace("}", ")")

    # Common scalar/tuple wrappers.
    expr = _strip_outer_wrapper(expr)

    # Handle very simple fractions written as a/b.
    if re.fullmatch(r"-?\d+(?:\.\d+)?/-?\d+(?:\.\d+)?", expr):
        num, den = expr.split("/", 1)
        return sp.Rational(num) / sp.Rational(den)

    # Parse common symbols explicitly.
    locals_map = {"pi": sp.pi, "e": sp.E, "I": sp.I}
    try:
        return parse_expr(expr, local_dict=locals_map, transformations=_TRANSFORMATIONS, evaluate=True)
    except Exception:
        return None


def _as_float(text: str) -> float | None:
    cleaned = _strip_string(_clean_units(text))
    cleaned = cleaned.replace("%", "")
    cleaned = cleaned.replace("+-", "")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except Exception:
        pass

    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", cleaned)
    if m:
        den = float(m.group(2))
        if den == 0:
            return None
        return float(m.group(1)) / den
    return None


def _equation_equal(prediction: str, reference: str, tolerance: float) -> bool:
    if sp is None:
        return False

    if "=" not in prediction or "=" not in reference:
        return False

    pred_lhs, pred_rhs = prediction.split("=", 1)
    ref_lhs, ref_rhs = reference.split("=", 1)

    # Compare normalized equation residuals: lhs-rhs.
    pred_expr = _to_sympy(f"({pred_lhs})-({pred_rhs})")
    ref_expr = _to_sympy(f"({ref_lhs})-({ref_rhs})")
    if pred_expr is None or ref_expr is None:
        return False
    try:
        return sp.simplify(pred_expr - ref_expr) == 0
    except Exception:
        pass
    try:
        return abs(float(sp.N(pred_expr)) - float(sp.N(ref_expr))) <= tolerance
    except Exception:
        return False


def _comma_list_equal(prediction: str, reference: str, tolerance: float) -> bool:
    pred_parts = _split_top_level_commas(prediction)
    ref_parts = _split_top_level_commas(reference)
    if pred_parts is None or ref_parts is None or len(pred_parts) != len(ref_parts):
        return False
    return all(math_equal(p, r, tolerance=tolerance) for p, r in zip(pred_parts, ref_parts))


def math_equal(prediction: str, reference: str, *, tolerance: float = 1e-6) -> bool:
    """Compare two answers using light symbolic/numeric equivalence.

    This is intentionally conservative. It accepts the common answer forms
    we see in math benchmarks without requiring the full Qwen dependency stack.
    """
    if prediction is None or reference is None:
        return False

    pred = _strip_string(prediction)
    ref = _strip_string(reference)

    if pred == ref:
        return True

    # Multiple choice answers are compared by final option letter.
    mc_pred = _extract_multiple_choice(prediction)
    mc_ref = _extract_multiple_choice(reference)
    if mc_pred in _MC_OPTIONS and mc_ref in _MC_OPTIONS:
        return mc_pred == mc_ref

    if _comma_list_equal(prediction, reference, tolerance):
        return True

    # Direct numeric compare.
    pred_num = _as_float(prediction)
    ref_num = _as_float(reference)
    if pred_num is not None and ref_num is not None:
        if math.isfinite(pred_num) and math.isfinite(ref_num):
            if abs(pred_num - ref_num) <= tolerance:
                return True
            # Accept percent-vs-decimal variants (e.g. 50 and 0.5).
            if abs(pred_num / 100.0 - ref_num) <= tolerance:
                return True
            if abs(pred_num - ref_num / 100.0) <= tolerance:
                return True

    if _equation_equal(prediction, reference, tolerance):
        return True

    if sp is None:
        return False

    pred_expr = _to_sympy(prediction)
    ref_expr = _to_sympy(reference)

    if pred_expr is None or ref_expr is None:
        return False

    try:
        if pred_expr == ref_expr:
            return True
    except Exception:
        pass

    try:
        diff = sp.simplify(pred_expr - ref_expr)
        if diff == 0:
            return True
    except Exception:
        pass

    try:
        if pred_expr.is_number and ref_expr.is_number:
            return abs(float(sp.N(pred_expr)) - float(sp.N(ref_expr))) <= tolerance
    except Exception:
        pass

    return False


@dataclass
class ParsedComparison:
    extracted_prediction: str
    extracted_reference: str
    exact_text_match: bool
    math_equivalent: bool


def compare_prediction(prediction_text: str, reference_text: str) -> ParsedComparison:
    pred = extract_answer(prediction_text)
    ref = extract_answer(reference_text)
    return ParsedComparison(
        extracted_prediction=pred,
        extracted_reference=ref,
        exact_text_match=_strip_string(pred) == _strip_string(ref),
        math_equivalent=math_equal(pred, ref),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a math answer with Qwen-style parsing.")
    parser.add_argument("--prediction", required=True, help="Model output text")
    parser.add_argument("--reference", required=True, help="Ground-truth answer text")
    args = parser.parse_args()

    result = compare_prediction(args.prediction, args.reference)
    print(f"extracted_prediction: {result.extracted_prediction}")
    print(f"extracted_reference:   {result.extracted_reference}")
    print(f"exact_text_match:      {result.exact_text_match}")
    print(f"math_equivalent:       {result.math_equivalent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())