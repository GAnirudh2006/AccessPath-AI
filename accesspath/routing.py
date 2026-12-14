"""Compare shortest, barrier-aware and uncertainty-aware paths on the same graph."""

import heapq
import math
from datetime import date

from .data import meters

PROFILES = {
    "Manual wheelchair": dict(step_free=True, smooth=True, max_grade=8),
    "Powered wheelchair": dict(step_free=True, smooth=False, max_grade=10),
    "Walking aid": dict(step_free=False, smooth=True, max_grade=12),
}
MODES = ("distance", "barriers", "evidence")
NEGATIVE = {"NoCurbRamp", "NoSidewalk", "SurfaceProblem", "Obstacle", "Steps"}


def age(text, today):
    try:
        when = date.fromisoformat(text + "-01" if len(text) == 7 else text)
        return max(0, (today - when).days / 365.25)
    except (ValueError, TypeError):
        return math.inf


def assess(edge, profile, today):
    reports = edge["evidence"]
    exclusions = []
    if profile["step_free"] and edge["way"] == "steps":
        exclusions.append("Mapped stairs")
    grade = edge.get("grade")
    if grade is not None and abs(grade) * 100 > profile["max_grade"]:
        exclusions.append(f"Estimated grade exceeds {profile['max_grade']}%")
    adverse = [r for r in reports if r["kind"] in NEGATIVE]
    if profile["step_free"] and any(
        r["kind"] in {"NoCurbRamp", "Steps", "NoSidewalk"} for r in adverse
    ):
        exclusions.append("Reported missing ramp, steps or missing sidewalk")
    if any(
        r["kind"] == "Obstacle" and (r["severity"] or 0) >= 4 and r["confirmed"]
        for r in adverse
    ):
        exclusions.append("Validated severe obstruction")
    # Aggregate maxima by type so repeated labels of one object cannot multiply its penalty.
    penalties = {}
    for r in adverse:
        strength = (r["severity"] or 3) / 5
        weight = 1.0 if r["confirmed"] else 0.65
        multiplier = 1.7 if profile["smooth"] and r["kind"] == "SurfaceProblem" else 1
        penalties[r["kind"]] = max(
            penalties.get(r["kind"], 0), strength * weight * multiplier
        )
    flags = []
    if not reports:
        flags.append("No matched observations")
    elif all(age(r["date"], today) > 3 for r in reports):
        flags.append("Only old or undated imagery")
    if any(age(r["date"], today) > 3 for r in adverse):
        flags.append("Older barrier report")
    if any(not r["confirmed"] for r in reports):
        flags.append("Unconfirmed observations")
    if grade is None:
        flags.append("Unknown grade")
    if {"CurbRamp", "NoCurbRamp"} <= {r["kind"] for r in reports}:
        flags.append("Mixed curb evidence on this street")
    length = edge["meters"]
    return dict(
        exclusions=exclusions,
        flags=flags,
        barrier=length * sum(penalties.values()),
        uncertainty=length * 0.25 * len(flags),
        adverse=len(adverse),
    )


class Planner:
    def __init__(self, data):
        self.data = data
        self.adj = {key: [] for key in data["nodes"]}
        for e in data["edges"].values():
            self.adj[e["a"]].append((e["b"], e["id"]))
            self.adj[e["b"]].append((e["a"], e["id"]))

    def route(
        self,
        start,
        end,
        profile,
        mode="evidence",
        algorithm="astar",
        today=None,
        closed=(),
        assessments=None,
    ):
        if start not in self.adj or end not in self.adj:
            raise ValueError("Select two mapped intersections.")
        if mode not in MODES or algorithm not in {"astar", "dijkstra"}:
            raise ValueError("Unknown routing method.")
        if any(k not in self.data["edges"] for k in closed):
            raise ValueError("Unknown segment closure.")
        nodes = self.data["nodes"]
        estimates = assessments if assessments is not None else {}
        today = today or date.today()

        def info(k):
            if k not in estimates:
                estimates[k] = assess(self.data["edges"][k], profile, today)
            return estimates[k]

        best = {start: 0}
        prev = {}
        todo = [(0, 0, start)]
        while todo:
            _, cost, u = heapq.heappop(todo)
            if cost > best[u]:
                continue
            if u == end:
                break
            for v, k in self.adj[u]:
                if k in closed:
                    continue
                e = self.data["edges"][k]
                a = info(k)
                if mode != "distance" and a["exclusions"]:
                    continue
                weight = e["meters"]
                if mode != "distance":
                    weight += a["barrier"]
                if mode == "evidence":
                    weight += a["uncertainty"]
                total = cost + weight
                if total >= best.get(v, math.inf):
                    continue
                best[v] = total
                prev[v] = (u, k)
                h = meters(nodes[v], nodes[end]) if algorithm == "astar" else 0
                heapq.heappush(todo, (total + h, total, v))
        if end not in best:
            return None
        path = []
        cur = end
        while cur != start:
            cur, k = prev[cur]
            path.append(k)
        path.reverse()
        segments = [self.data["edges"][k] for k in path]
        return dict(
            ids=path,
            cost=round(best[end], 3),
            meters=round(sum(e["meters"] for e in segments), 1),
            flagged=sum(bool(info(k)["flags"]) for k in path),
            excluded_on_profile=sum(bool(info(k)["exclusions"]) for k in path),
            adverse=sum(info(k)["adverse"] for k in path),
            details=[dict(id=k, **info(k)) for k in path],
        )

    def compare(self, start, end, profile, closed=(), today=None):
        checks = {}
        return {
            m: self.route(
                start, end, profile, m, today=today, closed=closed, assessments=checks
            )
            for m in MODES
        }


def choose_example(data):
    planner = Planner(data)
    profile = PROFILES["Manual wheelchair"]
    fallback = None
    for e in data["edges"].values():
        if not assess(e, profile, date.today())["exclusions"]:
            continue
        pair = [e["a"], e["b"]]
        results = planner.compare(*pair, profile)
        a, b = results["distance"], results["evidence"]
        if (
            a
            and b
            and a["excluded_on_profile"]
            and 1.15 * a["meters"] < b["meters"] < 5 * a["meters"]
        ):
            return pair
        if b:
            fallback = pair
    if fallback:
        return fallback
    first = next(iter(data["edges"].values()))
    return [first["a"], first["b"]]
