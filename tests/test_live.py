import json
from pathlib import Path
from io import BytesIO
import pytest
from PIL import Image
from accesspath import agent, sidewalk
from accesspath.data import ROOT, DEFAULT
from accesspath.routing import Planner, PROFILES, explain_change
from accesspath.benchmark import benchmark
from accesspath.geo import gps, snap
from accesspath.detector import Detector, model_path, photo
from accesspath.parity import compare, sample

G = sidewalk.load()
P = PROFILES["Manual wheelchair"]
A, B = G["default"]
WEIGHTS = ROOT / "models/accesspath_v8s_960.onnx"


def test_topology():
    src = json.loads(sidewalk.SOURCE.read_text(encoding="utf8"))
    assert len(G["nodes"]) == 2026 and len(G["edges"]) == 2253
    assert sorted(map(len, Planner(G).components())) == [3, 6, 2017]
    for key, e in G["edges"].items():
        way, i = key.split("-")
        assert src["ways"][way]["nodes"][int(i) : int(i) + 2] == [e["a"], e["b"]]
        assert e["points"] == [src["nodes"][e["a"]], src["nodes"][e["b"]]]
    assert len(json.loads(DEFAULT.read_text(encoding="utf8"))["edges"]) == 167


def test_overlay():
    base = Planner(G).route(A, B, P)
    k = base["ids"][len(base["ids"]) // 2]
    for kind in ["step", "stair"]:
        planner = Planner(G, {k: [kind, kind]})
        after = planner.route(A, B, P)
        assert k not in after["ids"] and after["cost"] > base["cost"]
        assert "changed" in explain_change(
            planner, A, B, P, (), "evidence", base, after, k, kind
        )
        assert planner.surcharge(k) == (180 if kind == "step" else 400)
        assert Planner(G, {}).route(A, B, P) == base
    assert Planner(G, {k: ["grab_bar", "ramp"]}).route(A, B, P) == base
    assert Planner(G, {k: ["grab_bar"]}).surcharge(k) == 0
    off = next(x for x in G["edges"] if x not in base["ids"])
    assert "off" in explain_change(
        Planner(G), A, B, P, (), "evidence", base, base, off, "step"
    )


def test_no_alternate():
    k = next(iter(G["edges"]))
    e = G["edges"][k]
    g = dict(nodes={n: G["nodes"][n] for n in [e["a"], e["b"], B]}, edges={k: e})
    m = Planner(g, {k: ["step"]})
    a, b = e["a"], e["b"]
    before = Planner(g).route(a, b, P, "barriers")
    after = m.route(a, b, P, "barriers")
    assert after["photo_cost"] == 180
    assert "No eligible alternative" in explain_change(
        m, a, b, P, (), "barriers", before, after, k, "step"
    )
    assert m.route(a, B, P) is None


@pytest.mark.parametrize(
    "ns,ew,expected", [("N", "W", (-77.05, 38.5)), ("S", "E", (77.05, -38.5))]
)
def test_gps(ns, ew, expected):
    class Camera:
        def getexif(self):
            return self

        def get_ifd(self, key):
            return {1: ns, 2: (38, 30, 0), 3: ew, 4: (77, 3, 0)}

    assert gps(Camera()) == pytest.approx(expected)


def test_photo_snap():
    im = Image.new("L", (100, 60))
    exif = Image.Exif()
    exif[274] = 6
    file = BytesIO()
    im.save(file, "JPEG", exif=exif)
    image, point = photo(file)
    assert image.size == (60, 100) and image.mode == "RGB" and point is None
    assert snap(G, None)[0] is None and snap(G, (0, 0))[0] is None
    key = next(iter(G["edges"]))
    midpoint = [sum(pair) / 2 for pair in zip(*G["edges"][key]["points"])]
    assert snap(G, midpoint)[0] == key
    with pytest.raises(OSError):
        photo(BytesIO(b"broken"))


def test_intents():
    streets = json.loads(DEFAULT.read_text(encoding="utf8"))
    assert agent.command("Inspect segment 4638", P, streets) == ("inspect", "4638")
    assert agent.command("Simulate closing segment 4638", P, streets) == (
        "close",
        "4638",
    )
    assert agent.command("Compare shortest vs barrier-aware", P, G)[0] == "compare"
    _, result = agent.command(
        "Avoid stairs and prefer verified sidewalks", PROFILES["Walking aid"], G
    )
    assert result["mode"] == "evidence" and result["step_free"]
    with pytest.raises(ValueError):
        agent.command("don't close segment 4638", P, streets)


def test_benchmark():
    expected = json.loads((ROOT / "reports/routing_benchmark.json").read_text())[
        "sidewalk"
    ]
    actual = benchmark(G)
    for result in [actual, expected]:
        for mode in result["modes"].values():
            mode.pop("mean_ms")
    assert actual == expected


def test_ramp_filter_and_checksum(monkeypatch, tmp_path):
    detector = object.__new__(Detector)
    monkeypatch.setattr(
        detector, "raw", lambda *a: [{"name": "ramp"}, {"name": "grab_bar"}]
    )
    assert detector.detect(None)[0] == [{"name": "grab_bar"}]
    fake = tmp_path / "invalid"
    fake.write_bytes(b"bad")
    with pytest.raises(ValueError):
        model_path({"ACCESSPATH_MODEL_PATH": str(fake)})


@pytest.mark.skipif(not WEIGHTS.exists(), reason="local export required")
def test_real_model():
    m = Detector(model_path({}))
    assert any(x["name"] == "grab_bar" for x in m.detect(sample("000013859"))[0])
    im = sample("000007452")
    assert any(x["name"] == "ramp" for x in m.raw(im, 0.001))
    assert all(x["name"] != "ramp" for x in m.detect(im, 0.001)[0])


@pytest.mark.skipif(
    not WEIGHTS.exists() or not (ROOT / "models/size_s_cap15_best.pt").exists(),
    reason="local weights required",
)
def test_parity():
    pytest.importorskip("ultralytics")
    rows = compare()
    assert sum(r["matched"] for r in rows) > 0
    for r in rows:
        assert r["torch"] == r["onnx"] == r["matched"]
        if r["matched"]:
            assert r["min_iou"] > 0.99 and r["max_delta"] < 0.001


def boot():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception and len(app.metric) == 3
    return app


def test_missing(monkeypatch):
    monkeypatch.setenv("ACCESSPATH_MODEL_PATH", "missing.onnx")
    for key in ("ACCESSPATH_MODEL_URL", "ACCESSPATH_HF_REPO", "ACCESSPATH_HF_FILENAME"):
        monkeypatch.delenv(key, raising=False)
    app = boot()
    assert any("Detector unavailable" in i.value for i in app.info)
    app.text_input[0].set_value("Inspect segment 4638")
    app.button[-1].click().run()
    assert not app.exception and app.session_state["inspection"]["id"] == "4638"
    app.selectbox[0].select("Street explorer").run()
    assert not app.exception and app.session_state["network"] == "Street explorer"
    for cmd in [
        "Avoid stairs and prefer verified sidewalks",
        "Compare shortest vs barrier-aware",
        "Simulate closing segment 4638",
        "Reopen segment 4638",
    ]:
        app.text_input[0].set_value(cmd)
        app.button[-1].click().run()
        assert not app.exception
        assert ("4638" in app.session_state["closed"]) == cmd.startswith("Simulate")
    assert app.session_state["mode"] == "evidence"


@pytest.mark.skipif(not WEIGHTS.exists(), reason="local export required")
def test_live_app(monkeypatch):
    monkeypatch.setenv("ACCESSPATH_MODEL_PATH", str(WEIGHTS))
    app = boot()

    def click(label):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception

    before = app.metric[2].value
    click("Stairs")
    assert not app.session_state["pins"]
    app.multiselect[0].set_value([0]).run()
    click("Attach & Reroute")
    assert app.session_state["pins"] and before != app.metric[2].value
    click("Clear pinned barriers / Reset")
    assert not app.session_state["pins"] and before == app.metric[2].value
