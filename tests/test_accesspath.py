import copy
import json
import unittest
from datetime import date
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from accesspath.agent import dialogue
from accesspath.data import DEFAULT, meters
from accesspath.review import attach
from accesspath.routing import PROFILES, Planner, assess
from accesspath.server import create_server, settings


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = json.loads(DEFAULT.read_text(encoding="utf8"))
        cls.p = Planner(cls.graph)
        cls.pair = cls.graph["default"]
        cls.profile = PROFILES["Manual wheelchair"]

    def test_snapshot_integrity(self):
        for k, e in self.graph["edges"].items():
            self.assertEqual(k, e["id"])
            self.assertGreaterEqual(
                e["meters"] + 0.0001,
                meters(self.graph["nodes"][e["a"]], self.graph["nodes"][e["b"]]),
            )
            self.assertTrue(
                all(o["source"] == "Project Sidewalk" for o in e["evidence"])
            )

    def test_reproducible_detour(self):
        r = self.p.compare(
            *self.pair, self.profile, today=date.fromisoformat(self.graph["snapshot"])
        )
        self.assertGreater(r["distance"]["excluded_on_profile"], 0)
        self.assertEqual(r["evidence"]["excluded_on_profile"], 0)
        self.assertGreater(r["evidence"]["meters"], r["distance"]["meters"])

    def test_start_equals_end(self):
        r = self.p.route(self.pair[0], self.pair[0], self.profile)
        self.assertEqual(r["meters"], 0)

    def test_close_all_outgoing(self):
        self.assertIsNone(
            self.p.route(
                *self.pair,
                self.profile,
                closed=[k for _, k in self.p.adj[self.pair[0]]],
            )
        )

    def test_algorithm_equivalence(self):
        for mode in ("evidence", "barriers", "distance"):
            a = self.p.route(*self.pair, self.profile, mode)
            b = self.p.route(*self.pair, self.profile, mode, algorithm="dijkstra")
            self.assertEqual(a["cost"], b["cost"])

    def test_uncertainty_and_conflicting_evidence(self):
        e = copy.deepcopy(next(iter(self.graph["edges"].values())))
        e.update(evidence=[], grade=None)
        a = assess(e, self.profile, date.today())
        self.assertIn("Unknown grade", a["flags"])
        self.assertIn("No matched observations", a["flags"])
        r = dict(date="2014-01", confirmed=False, severity=None)
        e["evidence"] = [dict(kind="CurbRamp", **r), dict(kind="NoCurbRamp", **r)]
        a = assess(e, self.profile, date.today())
        self.assertTrue(a["exclusions"])
        self.assertIn("Mixed curb evidence on this street", a["flags"])

    def test_closure_does_not_persist(self):
        a = self.p.compare(*self.pair, self.profile)
        edge = a["evidence"]["ids"][0]
        b = self.p.compare(*self.pair, self.profile, closed=[edge])["evidence"]
        self.assertTrue(b is None or edge not in b["ids"])
        self.assertEqual(a, self.p.compare(*self.pair, self.profile))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            self.p.route("missing", "missing", self.profile)
        with self.assertRaises(ValueError):
            settings({"max_grade": float("nan")})
        with self.assertRaises(ValueError):
            settings({"step_free": "false"})
        with self.assertRaises(ValueError):
            self.p.route(*self.pair, self.profile, closed=["missing"])

    def test_review_import_idempotent(self):
        g = copy.deepcopy(self.graph)
        k = next(iter(g["edges"]))
        hits = [dict(name="step", confidence=0.8, box={})]
        for _ in range(2):
            key = attach(g, k, hits, 0, "2024-03-01", "left", "local-photo")
        self.assertEqual(sum(e["id"] == key for e in g["edges"][k]["evidence"]), 1)
        self.assertTrue(assess(g["edges"][k], self.profile, date.today())["exclusions"])

    def test_agent_tools(self):
        k = self.p.route(*self.pair, self.profile)["ids"][0]
        actions = iter(
            [
                dict(action="compare_routes"),
                dict(action="inspect_segment", segment=k),
                dict(action="simulate_closure", segment=k),
                dict(action="finish"),
            ]
        )
        trace = dialogue(
            self.p,
            *self.pair,
            self.profile,
            "Compare, inspect and simulate a closure",
            lambda _: next(actions),
        )
        self.assertEqual(len(trace), 3)
        self.assertEqual(trace[1]["result"]["segment"], k)
        self.assertEqual(trace[2]["result"]["closed"], k)

    def test_agent_rejects_unknown_segment(self):
        trace = dialogue(
            self.p,
            *self.pair,
            self.profile,
            "inspect",
            lambda _: dict(action="inspect_segment", segment="made-up"),
        )
        self.assertEqual(len(trace), 4)
        self.assertIn("error", trace[-1]["result"])

    def test_http_entry_points(self):
        with create_server(self.graph, 0) as server:
            th = Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                self.assertIn(b"Route explorer", urlopen(url).read())
                self.assertEqual(
                    json.load(urlopen(url + "/api/map"))["default"], self.pair
                )

                def post(d):
                    req = Request(
                        url + "/api/compare",
                        data=json.dumps(d).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    return json.load(urlopen(req))

                self.assertTrue(
                    post(dict(start=self.pair[0], end=self.pair[1]))["evidence"]
                )
                with self.assertRaises(HTTPError):
                    post({"start": "invalid", "end": "invalid"})
            finally:
                server.shutdown()
                th.join()


if __name__ == "__main__":
    unittest.main()
