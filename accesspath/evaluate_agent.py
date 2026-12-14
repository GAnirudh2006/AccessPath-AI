"""Compare local LLM preference extraction with a small explicit keyword baseline."""

import argparse
import json
import re
from pathlib import Path

from .agent import dialogue, interpret, local_model
from .data import DEFAULT
from .routing import PROFILES, Planner
from .server import settings

CASES = [
    (
        "I use a manual wheelchair, need a step-free route and a 5 percent maximum grade.",
        "Manual wheelchair",
        True,
        True,
        5,
    ),
    ("Powered wheelchair, maximum grade 6%.", "Powered wheelchair", True, False, 6),
    ("I use a walking aid and prefer smooth surfaces.", "Walking aid", False, True, 12),
    (
        "I get around with a cane. Stairs are fine but I want to avoid uneven ground.",
        "Walking aid",
        False,
        True,
        12,
    ),
    (
        "My chair is electric. I want smooth pavement and at most 4 percent grade.",
        "Powered wheelchair",
        True,
        True,
        4,
    ),
    (
        "Manual wheelchair, but rough surfaces are okay with me.",
        "Manual wheelchair",
        True,
        False,
        8,
    ),
]


def keywords(text):
    text = text.lower()
    name = next((n for n in PROFILES if n.lower() in text), "Manual wheelchair")
    values = PROFILES[name].copy()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", text)
    if m:
        values["max_grade"] = float(m.group(1))
    if "smooth" in text:
        values["smooth"] = True
    if "rough surfaces are okay" in text:
        values["smooth"] = False
    if "step-free" in text:
        values["step_free"] = True
    return dict(profile=name, **values)


def evaluate(model):
    generate = local_model(model)
    audit = []
    for question, name, steps, smooth, grade in CASES:
        expected = dict(profile=name, step_free=steps, smooth=smooth, max_grade=grade)
        plain = keywords(question)
        raw = interpret(question, generate)
        actual = dict(profile=raw.get("profile"), **settings(raw))
        audit.append(
            dict(
                question=question,
                expected=expected,
                keyword=plain,
                llm=raw,
                keyword_exact=plain == expected,
                llm_exact=actual == expected,
            )
        )
    graph = json.loads(DEFAULT.read_text(encoding="utf8"))
    planner = Planner(graph)
    trace = dialogue(
        planner,
        *graph["default"],
        PROFILES["Manual wheelchair"],
        "Compare the routes, then inspect one segment of the evidence-aware route.",
        generate,
    )
    return dict(
        model=model,
        n=len(CASES),
        keyword_exact=sum(x["keyword_exact"] for x in audit),
        llm_exact=sum(x["llm_exact"] for x in audit),
        cases=audit,
        tool_trace=trace,
        interpretation="Exploratory hand-written examples. Exact match covers four settings; unresolved text is recorded separately.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="llama.cpp")
    p.add_argument("--output", type=Path, default=Path("reports/language.json"))
    a = p.parse_args()
    result = evaluate(a.model)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(
        "Keyword",
        result["keyword_exact"],
        "LLM",
        result["llm_exact"],
        "of",
        result["n"],
    )
