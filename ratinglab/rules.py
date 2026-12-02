"""The rule language the agent writes in, and its validator (guardrail #1).

A rule is a small JSON object. Every field is optional; an empty rule {} is
FIDE's current system (the control). The language is deliberately AGE-BLIND:
there is no field that can take age, birth year, sex, federation, country or
title as an input, and anything outside the whitelist is rejected before it
runs. The agent can only change how ratings react to *results*, *rating
levels* and *time away*.

Fields:
  divisor        int 300-700. Logistic table divisor (FIDE = 400). The
                 400-point cap stretches with it.
  band_divisor   {"split": 1400-2600, "low": 300-700, "high": 300-700}.
                 Divisor depends on the pair's mean official rating.
                 Overrides `divisor`.
  return_offset  {"1-2y": pts, "2-4y": pts, "4y+": pts}, each -250..250.
                 Applied once when a player returns after a break that long.
  k_floor        {"below": 1200-2400, "k": 10-40}. Players officially rated
                 below `below` use K = max(FIDE K, k).
  form_k         {"threshold": 0.2-4.0, "mult": 1.0-2.5}. "Form" is a
                 player's decayed running sum of (score - expected) over their
                 own previous games. When form > threshold, K is multiplied by
                 mult (capped at 40). An age-blind way to let improving players
                 catch up.
  momentum       0-40. Each month a player plays, their rating is nudged by
                 momentum x form Elo points (form from earlier months only).
"""
import json

PROTECTED_WORDS = ("age", "birth", "born", "year", "junior", "senior", "sex", "gender", "female",
                   "male", "woman", "women", "girl", "boy", "fed", "country", "nation", "region",
                   "race", "caste", "religion", "title", "disab")

SPEC = {
    "divisor": ("int", 300, 700),
    "band_divisor": {"split": ("int", 1400, 2600), "low": ("int", 300, 700), "high": ("int", 300, 700)},
    "return_offset": {"1-2y": ("num", -250, 250), "2-4y": ("num", -250, 250), "4y+": ("num", -250, 250)},
    "k_floor": {"below": ("int", 1200, 2400), "k": ("num", 10, 40)},
    "form_k": {"threshold": ("num", 0.2, 4.0), "mult": ("num", 1.0, 2.5)},
    "momentum": ("num", 0, 40),
}


class RuleError(ValueError):
    pass


def _check_value(path, v, spec):
    kind, lo, hi = spec
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise RuleError(f"{path} must be a number, got {v!r}")
    if kind == "int":
        if float(v) != int(v):
            raise RuleError(f"{path} must be a whole number, got {v!r}")
        v = int(v)
    if not lo <= v <= hi:
        raise RuleError(f"{path} must be between {lo} and {hi}, got {v}")
    return round(float(v), 2) if kind == "num" else v


def validate(rule):
    """Return a normalised copy of the rule or raise RuleError with a clear reason."""
    if isinstance(rule, str):
        try:
            rule = json.loads(rule)
        except json.JSONDecodeError as e:
            raise RuleError(f"rule is not valid JSON: {e}")
    if not isinstance(rule, dict):
        raise RuleError("rule must be a JSON object")
    out = {}
    for key, val in rule.items():
        low = str(key).lower()
        if key not in SPEC:
            if any(w in low for w in PROTECTED_WORDS):
                raise RuleError(f"'{key}' looks like a protected attribute (age, sex, federation, "
                                "title...). Rules may not treat people differently by who they are, "
                                "only by results, rating level and time away.")
            raise RuleError(f"unknown field '{key}'. Allowed: {', '.join(SPEC)}")
        spec = SPEC[key]
        if isinstance(spec, tuple):
            out[key] = _check_value(key, val, spec)
            continue
        if not isinstance(val, dict):
            raise RuleError(f"{key} must be an object with keys {list(spec)}")
        sub = {}
        for k2, v2 in val.items():
            if k2 not in spec:
                raise RuleError(f"unknown key '{k2}' in {key}. Allowed: {list(spec)}")
            sub[k2] = _check_value(f"{key}.{k2}", v2, spec[k2])
        if key in ("band_divisor", "k_floor", "form_k") and set(sub) != set(spec):
            raise RuleError(f"{key} needs all of {list(spec)}")
        if key == "return_offset" and not sub:
            raise RuleError("return_offset needs at least one break length")
        out[key] = sub
    # drop no-op settings so equivalent rules share one canonical form
    if out.get("divisor") == 400:
        out.pop("divisor")
    if "band_divisor" in out:
        out.pop("divisor", None)
        bd = out["band_divisor"]
        if bd["low"] == bd["high"]:
            out.pop("band_divisor")
            if bd["low"] != 400:
                out["divisor"] = bd["low"]
    if "return_offset" in out:
        out["return_offset"] = {k: v for k, v in out["return_offset"].items() if v != 0}
        if not out["return_offset"]:
            out.pop("return_offset")
    if out.get("momentum") == 0:
        out.pop("momentum")
    if "form_k" in out and out["form_k"]["mult"] == 1.0:
        out.pop("form_k")
    return out


def canonical(rule):
    """Stable string key: two rules that behave the same get the same key."""
    return json.dumps(validate(rule), sort_keys=True, separators=(",", ":"))
