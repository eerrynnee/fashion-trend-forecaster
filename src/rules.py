"""Rule-based forecaster (the expert-system part), using forward chaining.

Working memory is a dictionary of facts. Two components put facts in:
  - the k-NN classifier:  stage, stage_confidence
  - cycle analysis:       n_peaks, last_peak, months_since_peak, dormant_since_peak,
                          own_gap, pooled gap quartiles, seasonal, ...
  - the recent trend:     trend_direction (used only as a fallback)

Forward chaining: the engine repeatedly looks for a rule whose conditions are all
true and that has not fired yet, fires it (adds its conclusions as new facts),
and starts again, until no rule can fire. Rules are tried in the order listed, so
an earlier rule wins when two rules would set the same fact: a fact, once set,
is never overwritten. Every rule that fires is written to the trace, which is the
explanation shown to the user.

Final facts the rest of the system reads:
  direction       'up' | 'flat' | 'down'  over the next 12 months
  conclusion      one-line verdict
  revival_window  (first month index, last month index) or None
  action          suggestion for a fashion business
"""
import pandas as pd


class Rule:
    def __init__(self, name, conditions, conclusions, because):
        self.name = name
        self.conditions = conditions        # list of (text, function(facts) -> bool)
        self.conclusions = conclusions      # {fact: value or function(facts) -> value}
        self.because = because              # explanation template, may use {fact} fields

    def applies(self, facts):
        return all(test(facts) for _, test in self.conditions)


def has(name):
    return lambda f: f.get(name) is not None


# ---------------------------------------------------------------------------
# The rule base. Order matters: earlier rules have priority.
# ---------------------------------------------------------------------------
RULES = [
    # --- guard: an item with almost no searches cannot be judged
    Rule("R0 too little data",
         [("average of the last 12 months < 1", lambda f: f["recent_mean"] < 1)],
         {"uncertain": True, "direction": "flat", "conclusion": "too few searches to judge"},
         "the item has had almost no searches in the last year"),

    # --- how much to trust the classifier
    Rule("R1 low confidence",
         [("k-NN confidence < 0.5", lambda f: f["stage_confidence"] < 0.5)],
         {"uncertain": True},
         "only {stage_confidence:.0%} of the nearest neighbours agree on the stage"),
    Rule("R2 confident",
         [("k-NN confidence >= 0.5", lambda f: f["stage_confidence"] >= 0.5)],
         {"uncertain": False},
         "{stage_confidence:.0%} of the nearest neighbours agree that the stage is {stage}"),

    # --- how long a return usually takes for this item
    Rule("R3 gap from own history",
         [("item has 2+ confirmed peaks", lambda f: f["n_peaks"] >= 2)],
         {"gap_low": lambda f: 0.75 * f["own_gap"], "gap_high": lambda f: 1.25 * f["own_gap"],
          "gap_source": "own"},
         "its own peaks were on average {own_gap:.0f} months apart"),
    Rule("R4 gap from other items",
         [("item has exactly 1 confirmed peak", lambda f: f["n_peaks"] == 1),
          ("gaps of other items are known", has("pooled_gap_median"))],
         {"gap_low": lambda f: f["pooled_gap_q25"], "gap_high": lambda f: f["pooled_gap_q75"],
          "gap_source": "other items"},
         "other items usually peaked again {pooled_gap_q25:.0f}-{pooled_gap_q75:.0f} months after a peak"),

    # --- revival logic
    Rule("R5 revival in progress",
         [("stage is Rising", lambda f: f["stage"] == "Rising"),
          ("it peaked before", lambda f: f["n_peaks"] >= 1),
          ("it went dormant after that peak", lambda f: f["dormant_since_peak"])],
         {"conclusion": "revival in progress", "direction": "up",
          "revival_window": lambda f: (f["now"] + 1, f["now"] + 24)},
         "it is climbing again after an earlier peak and a dormant period"),
    Rule("R6 revival due",
         [("stage is Dormant or Declining", lambda f: f["stage"] in ("Dormant", "Declining")),
          ("it peaked before", lambda f: f["n_peaks"] >= 1),
          ("the usual gap is known", has("gap_low")),
          ("the usual gap has not run out", lambda f: f["now"] <= f["last_peak"] + f["gap_high"])],
         {"conclusion": "faded, revival expected",
          "revival_window": lambda f: (max(f["now"] + 1, int(f["last_peak"] + f["gap_low"])),
                                       int(f["last_peak"] + f["gap_high"]))},
         "last peak was {months_since_peak} months ago and the usual gap is "
         "{gap_low:.0f}-{gap_high:.0f} months ({gap_source})"),
    Rule("R7 revival overdue",
         [("stage is Dormant or Declining", lambda f: f["stage"] in ("Dormant", "Declining")),
          ("it peaked before", lambda f: f["n_peaks"] >= 1),
          ("the usual gap is known", has("gap_low")),
          ("the usual gap has run out", lambda f: f["now"] > f["last_peak"] + f["gap_high"])],
         {"conclusion": "faded, overdue: no revival expected soon"},
         "{months_since_peak} months since its last peak is longer than the usual "
         "{gap_low:.0f}-{gap_high:.0f} months"),
    Rule("R8 never peaked",
         [("stage is Dormant", lambda f: f["stage"] == "Dormant"),
          ("it has no confirmed peak", lambda f: f["n_peaks"] == 0)],
         {"conclusion": "dormant, never peaked: no revival to expect"},
         "there is no earlier peak to come back to"),
    Rule("R9 revival soon means up",
         [("a revival window exists", has("revival_window")),
          ("it starts within 12 months", lambda f: f["revival_window"][0] <= f["now"] + 12)],
         {"direction": "up"},
         "the expected revival starts within the next 12 months"),

    # --- seasonal items
    Rule("R10 seasonal upswing",
         [("stage is Rising", lambda f: f["stage"] == "Rising"),
          ("item is seasonal", lambda f: f["seasonal"]),
          ("no long-term climb", lambda f: f["slope36"] <= 0)],
         {"direction": "flat", "conclusion": "seasonal upswing, not a lasting trend"},
         "it rises every year at this time, but its 3-year trend is not going up"),

    # --- stage -> direction (when the classifier is trusted).
    # These were set on the development cutoffs (Dec 2008-2011) only; see docs/system_design.md.
    Rule("R11 rising",
         [("stage is Rising", lambda f: f["stage"] == "Rising"),
          ("classifier is trusted", lambda f: not f["uncertain"]),
          ("last year's trend is not down", lambda f: f["trend_direction"] != "down")],
         {"direction": "up", "conclusion": "rising"},
         "the classifier says Rising and the last 12 months were not falling"),
    Rule("R12 at peak",
         [("stage is Peak", lambda f: f["stage"] == "Peak"),
          ("classifier is trusted", lambda f: not f["uncertain"])],
         {"direction": "flat", "conclusion": "at its peak: expect it to level off"},
         "items at a peak usually level off over the next year"),
    Rule("R13 declining",
         [("stage is Declining", lambda f: f["stage"] == "Declining"),
          ("classifier is trusted", lambda f: not f["uncertain"]),
          ("last year's trend is down", lambda f: f["trend_direction"] == "down")],
         {"direction": "down", "conclusion": "fading"},
         "the classifier says Declining and the last 12 months were falling"),
    Rule("R14 dormant has a floor",
         [("stage is Dormant", lambda f: f["stage"] == "Dormant"),
          ("classifier is trusted", lambda f: not f["uncertain"]),
          ("last year's trend is not up", lambda f: f["trend_direction"] != "up")],
         {"direction": "flat", "conclusion": "dormant"},
         "a dormant item has little room left to fall"),

    # --- fallback: when the classifier is unsure, or the stage and trend disagree
    Rule("R15 unsure stage",
         [("classifier is unsure", lambda f: f["uncertain"])],
         {"conclusion": "stage unclear: watch"},
         "the stage is unclear"),
    Rule("R16 follow the trend",
         [("no direction yet", lambda f: f.get("direction") is None)],
         {"direction": lambda f: f["trend_direction"],
          "conclusion": lambda f: f"{f['stage'].lower()}, following last year's trend"},
         "nothing more specific applies, so the forecast follows the last 12 months' trend ({trend_direction})"),

    # --- business action
    Rule("R17 action: stock up", [("direction is up", lambda f: f.get("direction") == "up")],
         {"action": "stock up"}, "interest is expected to grow"),
    Rule("R18 action: reduce stock", [("direction is down", lambda f: f.get("direction") == "down")],
         {"action": "reduce stock"}, "interest is expected to fall"),
    Rule("R19 action: hold", [("direction is flat", lambda f: f.get("direction") == "flat")],
         {"action": "hold"}, "interest is expected to stay about the same"),
]


def forward_chain(facts, rules=RULES):
    """Run the rules on a copy of `facts`. Returns (final facts, trace)."""
    facts = dict(facts)
    fired, trace = set(), []
    changed = True
    while changed:
        changed = False
        for rule in rules:
            if rule.name in fired:
                continue
            try:
                ok = rule.applies(facts)
            except (KeyError, TypeError):
                ok = False              # a fact the rule needs is missing
            if not ok:
                continue
            new = {}
            for key, value in rule.conclusions.items():
                if facts.get(key) is None:
                    new[key] = value(facts) if callable(value) else value
            facts.update(new)
            fired.add(rule.name)
            try:
                reason = rule.because.format(**facts)
            except (KeyError, ValueError, TypeError):
                reason = rule.because
            trace.append({"rule": rule.name,
                          "if": [text for text, _ in rule.conditions],
                          "then": new, "because": reason})
            changed = True
            break                       # start again from the top: earlier rules first
    facts.setdefault("conclusion", "no conclusion")
    facts.setdefault("revival_window", None)
    return facts, trace


def explain(facts, trace, months=None):
    """Readable explanation of a forecast."""
    def m(i):
        if months and i is not None:
            return str(pd.Period(months[0], freq="M") + int(i))   # also works past 2025-12
        return f"month {i}"
    lines = []
    for step in trace:
        if not step["then"]:
            continue
        then = ", ".join(f"{k} = {v}" for k, v in step["then"].items() if k != "revival_window")
        if "revival_window" in step["then"]:
            a, b = step["then"]["revival_window"]
            then = (then + ", " if then else "") + f"revival window = {m(a)} to {m(b)}"
        lines.append(f"  {step['rule']}: {then}\n      because {step['because']}")
    return "\n".join(lines)
