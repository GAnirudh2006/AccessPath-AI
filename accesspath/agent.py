"""A bounded, local, tool-using assistant for exploring a computed route."""

import json
import re
import urllib.request

from .routing import PROFILES

TOOLS = {
    "compare_routes": "Return the three route summaries for the selected profile and endpoints.",
    "inspect_segment": "Read source observations and uncertainty for a segment in those routes. Supply segment.",
    "simulate_closure": "Compare routes with one additional segment temporarily closed. Supply segment.",
}


def dialogue(planner, start, end, profile, question, generate, closed=()):
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 800:
        raise ValueError("Use 1 to 800 characters.")
    routes = planner.compare(start, end, profile, closed)
    valid = {k for r in routes.values() if r for k in r["ids"]}
    available = dict(TOOLS)
    if not re.search(
        r"\b(clos(?:e|ed|ure|ures)|clos(?:ing)|blocked|blocking|shut|impassable)\b",
        question,
        re.I,
    ):
        available.pop("simulate_closure")

    def compact(result):
        return {
            k: (
                {t: v[t] for t in ("meters", "ids", "flagged", "excluded_on_profile")}
                if v
                else None
            )
            for k, v in result.items()
        }

    history = [
        {
            "role": "system",
            "content": (
                "You help inspect a research street map. Never assert a route is safe. "
                "Select tools using one JSON object: {action:tool_name,segment:optional_id}. "
                "After reading evidence you may return {action:finish}. "
                "Inspect a segment for a question about evidence; simulate closure only for an explicit what-if. "
                "Inspect the first recommended segment if the user gives no specific ID. "
                "Each tool result is shown to the user. Finish when their question is answered. Tools: "
                + json.dumps(available)
                + "\nAvailable segment IDs: "
                + json.dumps(sorted(valid))
            ),
        },
        {"role": "user", "content": question},
    ]
    trace = []
    previous = set()
    for turn in range(4):
        action = generate(history)
        if not isinstance(action, dict):
            raise ValueError("The local model returned an invalid decision.")
        tool = action.get("action")
        if tool == "finish" and trace:
            break
        signature = (tool, str(action.get("segment", "")))
        if signature in previous and trace and "error" not in trace[-1]["result"]:
            break
        previous.add(signature)
        if tool == "compare_routes" or (turn == 0 and tool == "finish"):
            tool = "compare_routes"
            result = compact(routes)
        elif (
            tool in available
            and tool in {"inspect_segment", "simulate_closure"}
            and (
                action.get("segment") in valid
                or (tool == "inspect_segment" and not action.get("segment") and valid)
            )
        ):
            preferred = routes["evidence"] or routes["distance"]
            k = action.get("segment") or preferred["ids"][0]
            if tool == "simulate_closure":
                result = {
                    "closed": k,
                    "routes": compact(
                        planner.compare(start, end, profile, set(closed) | {k})
                    ),
                }
            else:
                edge = planner.data["edges"][k]
                result = {
                    "segment": k,
                    "osm_way": edge["osm"],
                    "observations": edge["evidence"][:12],
                    "total_observations": len(edge["evidence"]),
                }
        else:
            result = {"error": "Choose compare_routes or a segment in its result."}
        trace.append({"tool": tool, "result": result})
        history.extend(
            [
                {"role": "assistant", "content": json.dumps(action)},
                {"role": "user", "content": "Tool result " + json.dumps(result)},
            ]
        )
    return trace


def local_model(model, timeout=120):
    def generate(messages):
        if model == "llama.cpp":
            if messages[0]["content"].startswith("Convert"):
                fields = {
                    "profile": {"type": "string", "enum": list(PROFILES)},
                    "step_free": {"type": "boolean"},
                    "smooth": {"type": "boolean"},
                    "max_grade": {"type": "number", "minimum": 0, "maximum": 100},
                    "unresolved": {"type": "array", "items": {"type": "string"}},
                }
                required = list(fields)
            else:
                ids = json.loads(
                    messages[0]["content"].split("\nAvailable segment IDs: ")[-1]
                )
                tools = json.loads(
                    messages[0]["content"]
                    .split("Tools: ")[-1]
                    .split("\nAvailable segment IDs: ")[0]
                )
                fields = {
                    "action": {"type": "string", "enum": [*tools, "finish"]},
                    "segment": {"type": "string", "enum": ids or [""]},
                }
                required = ["action"]
            schema = {
                "type": "object",
                "properties": fields,
                "required": required,
                "additionalProperties": False,
            }
            body = dict(
                messages=messages,
                temperature=0,
                max_tokens=200,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "decision", "schema": schema},
                },
            )
            req = urllib.request.Request(
                "http://127.0.0.1:8080/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.loads(
                    json.load(response)["choices"][0]["message"]["content"]
                )
        body = dict(
            model=model,
            messages=messages,
            stream=False,
            format="json",
            options={"temperature": 0},
        )
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(json.load(response)["message"]["content"])

    return generate


def interpret(text, generate):
    prompts = [
        {
            "role": "system",
            "content": "Convert the user's mobility request to a JSON object with "
            "profile (Manual wheelchair, Powered wheelchair, Walking aid), step_free (boolean), smooth (boolean), "
            "max_grade (number in percent) and unresolved (array of strings for unsupported or unclear requests). "
            "Use the closest preset and retain its defaults unless the user asks otherwise: "
            + json.dumps(PROFILES),
        },
        {"role": "user", "content": text},
    ]
    return generate(prompts)

def command(question,current,graph,generate=None):
    """Only explicit closures change the session. No generated text executes as code."""
    from .preferences import preview
    text=question.strip().lower().rstrip(".!?")
    if not text or len(text)>800:
        raise ValueError("Enter a command of up to 800 characters.")
    segment=re.fullmatch(r"(?:please )?(inspect|show|simulate closing|close|reopen|open) (?:segment )?#?(\d+(?:-\d+)?)",text)
    if segment:
        verb,key=segment.groups()
        if key not in graph["edges"]:
            raise ValueError("Unknown segment for this network. Use Street explorer for 4638.")
        action={"show":"inspect","simulate closing":"close","open":"reopen"}.get(verb,verb)
        return action,key
    if text.startswith("compare"):
        return "compare",None
    prefer=bool(re.search(r"\bprefer (?:verified sidewalks|evidence[- ]aware)(?: routes?)?\b",text))
    cleaned=re.sub(r"(?: and )?prefer (?:verified sidewalks|evidence[- ]aware)(?: routes?)?","",text).strip(" ,")
    result=preview(cleaned,current) if cleaned else dict(current,unresolved=[])
    if result["unresolved"] and generate:
        try:
            from .server import settings
            proposed=interpret(question,generate)
            checked=settings(proposed)
            if not proposed.get("unresolved") and proposed.get("profile") in PROFILES:
                result=dict(checked,profile=proposed["profile"],unresolved=[])
        except (ValueError,TypeError,KeyError,OSError,AttributeError,IndexError):
            pass
    if result.pop("unresolved"):
        raise ValueError("Try ‘Avoid stairs and prefer verified sidewalks’, ‘Compare routes’ or ‘Inspect segment’ followed by an ID.")
    if prefer:
        result["mode"]="evidence"
    return "preferences",result
