"""AccessPath AI · public validation-demo entrypoint."""

import json
import os
import hashlib
from io import BytesIO

import streamlit as st
from streamlit_folium import st_folium
from PIL import Image
from accesspath import agent, sidewalk
from accesspath.data import ROOT, DEFAULT
from accesspath.detector import Detector, model_path, photo, annotate
from accesspath.geo import snap
from accesspath.mapview import TITLES, render
from accesspath.routing import PROFILES, PHOTO_COST, Planner, explain_change
from accesspath.parity import sample

st.set_page_config(
    page_title="AccessPath AI · Washington, D.C.", layout="wide", page_icon="🧭"
)
state = st.session_state


def setting(key):
    if os.getenv(key):
        return os.environ[key]
    try:
        return st.secrets.get(key, "")
    except (FileNotFoundError, KeyError):
        return ""


@st.cache_resource
def detector(config):
    return Detector(model_path(config))


@st.cache_resource
def networks():
    return {
        "Sidewalks & crossings": sidewalk.load(),
        "Street explorer": json.loads(DEFAULT.read_text(encoding="utf8")),
    }


def reset():
    for key in list(state):
        if key != "network":
            del state[key]


def forget_change():
    state.pop("change", None)
    state.pop("selection", None)


def set_profile():
    state.update(PROFILES[state.profile])
    state.max_grade = float(state.max_grade)
    forget_change()


def current():
    return {key: state[key] for key in ("step_free", "smooth", "max_grade")}


def route_planner():
    return Planner(
        graph, state.pins, {"step": state.step_cost, "stair": state.stair_cost}
    )


def reroute(key, kinds=None, close=None):
    old = route_planner().compare(
        state.origin, state.destination, current(), state.closed
    )
    if close is not None:
        if close:
            state.closed.add(key)
        else:
            state.closed.discard(key)
        action = "simulated closure" if close else "reopening"
    else:
        prior = set(state.pins.get(key, []))
        added = set(kinds) - prior
        if not added:
            state.notice = "These barriers are already confirmed on this segment."
            return
        state.pins[key] = sorted(prior | added)
        penalty = sum(route_planner().costs[x] for x in added)
        action = f"confirmed {', '.join(sorted(added))} (+{penalty} m equivalent)"
    state.change = (old, key, action)
    state.notice = f"Segment {key} · {action}"


def ask():
    try:
        text = state.question.strip()
        target = graph
        if "4638" in text and "inspect" in text.lower():
            target = networks()["Street explorer"]
        backend = setting("ACCESSPATH_LLM")
        action, value = agent.command(
            text,
            dict(profile=state.profile, **current()),
            target,
            agent.local_model(backend, timeout=8) if backend else None,
        )
        state.pop("inspection", None)
        if action == "preferences":
            state.update(value)
            forget_change()
            state.notice = "Updated mobility preferences. Evidence-aware favors better documented segments."
        elif action == "inspect":
            state.inspection = target["edges"][value]
            if target is graph:
                state.selection = value
            edge = state.inspection
            state.notice = (
                f"Segment {value} · {edge['way']} · {edge['meters']:.1f} m · {len(edge['evidence'])} reports."
                + (
                    " Switch to Street explorer to route here."
                    if target is not graph
                    else ""
                )
            )
        elif action == "compare":
            comparison = route_planner().compare(
                state.origin, state.destination, current(), state.closed
            )
            state.notice = " · ".join(
                TITLES[m]
                + (
                    f" {r['meters']:.1f} m, score {r['cost']:.1f}"
                    if r
                    else " unavailable"
                )
                for m, r in comparison.items()
            )
        else:
            reroute(value, close=action == "close")
    except ValueError as exc:
        state.notice = str(exc)


def point_name(key):
    lon, lat = graph["nodes"][key]
    if "names" in graph:
        return f"Near {graph['names'][key]} · {lat:.5f}, {lon:.5f} · {key}"
    return (
        "Junction "
        + ", ".join(sorted(k for _, k in planner.adj[key]))
        + f" · {lat:.5f}, {lon:.5f}"
    )


def segment_name(k):
    edge = graph["edges"][k]
    nearby = graph.get("names", {}).get(edge["a"], "")
    return f"{k} · {edge['way']} · {edge['meters']:.1f} m {nearby}"


def new_photo(name):
    state.choice = name
    state.photo_number = state.get("photo_number", 0) + 1
    state.pop("prediction", None)
    state.pop("selection", None)


def photo_panel():
    st.subheader("Check a photo")
    st.caption(
        "Try an annotated validation example or upload a photo. Sample locations are hypothetical."
    )
    choices = {"Stairs": "000000453", "Handrail": "000013859", "Ledge FP": "000130855"}
    for col, label in zip(st.columns(3), choices):
        col.button(label, on_click=new_photo, args=(label,), width="stretch")
    upload = st.file_uploader(
        "JPEG or PNG · 24 MB limit",
        type=["jpg", "jpeg", "png"],
        key="upload",
        on_change=new_photo,
        args=("Upload",),
    )
    if upload and state.get("choice") != "Upload":
        st.button("Use uploaded photo", on_click=new_photo, args=("Upload",))
    conf = st.slider("Detection confidence", 0.15, 0.60, 0.25, 0.05)
    st.caption("Try 0.30 to compare the validation F1 operating point.")
    with st.expander("Why is ramp disabled?"):
        st.write(
            "100 training boxes. At confidence 0.25 the model missed all 11 large validation ramps. At 0.05 it produced 1 true positive and 47 false positives. Ramp predictions are discarded."
        )
    if model is None:
        return
    choice = state.get("choice")
    if not choice or (choice == "Upload" and not upload):
        return
    identity = (
        hashlib.sha256(upload.getbuffer()).hexdigest() if choice == "Upload" else choice
    )
    token = (identity, conf, state.photo_number)
    if state.get("prediction", {}).get("token") != token:
        try:
            image, point = (
                photo(BytesIO(upload.getvalue()))
                if choice == "Upload"
                else (sample(choices[choice]), None)
            )
            hits, ms = model.detect(image, conf)
            state.prediction = dict(
                token=token, hits=hits, ms=ms, point=point, image=annotate(image, hits)
            )
        except (
            OSError,
            ValueError,
            Image.DecompressionBombError,
            TypeError,
            SyntaxError,
        ):
            st.error(
                "Cannot read this image. Use a valid JPEG or PNG up to 65 megapixels."
            )
            return
        except Exception:
            st.error("Inference failed. Check the ONNX export and available memory.")
            return
    result = state.prediction
    hits = result["hits"]
    st.image(result["image"], width="stretch")
    st.caption(
        f"{len(hits)} detections · {result['ms']:.1f} ms CPU per image · all boxes share this pass"
    )
    if choice in choices:
        st.caption(
            "Adapted from Stolberg’s validation dataset · CC BY 4.0 · original review outlines may remain. Numbered labels are live predictions."
        )
    if choice == "Ledge FP":
        st.warning(
            "Known false positive. A storefront ledge can resemble a step. Check before confirming."
        )
    if not hits:
        st.info("No supported detections. Missed barriers are possible.")
        return
    st.table(
        [
            {
                "ID": i + 1,
                "Class": h["name"],
                "Score": f"{h['confidence']:.1%}",
                "Role": "Support feature (0 penalty)"
                if h["name"] == "grab_bar"
                else "Barrier (confirm to penalize)",
            }
            for i, h in enumerate(hits)
        ]
    )
    valid = [i for i, h in enumerate(hits) if h["name"] in ("step", "stair")]
    if not valid:
        return
    key, message = snap(graph, result["point"])
    st.caption(message)
    active = routes[state.mode] or routes["distance"]
    path = active["ids"] if active else []
    if state.get("selection") not in graph["edges"]:
        state.selection = key or (
            path[len(path) // 2] if path else next(iter(graph["edges"]))
        )
    if path:
        quick = st.selectbox(
            "Quick pick from active route",
            path,
            index=None,
            format_func=segment_name,
            placeholder="Choose route segment",
            key="quick_" + str(token) + str(path),
        )
        if quick in path and st.button("Highlight route segment"):
            state.selection = quick
    segment = st.selectbox(
        "Assign location · all segments",
        list(graph["edges"]),
        format_func=segment_name,
        key="selection",
    )
    confirmed = st.multiselect(
        "Confirm visible barriers",
        valid,
        format_func=lambda i: (
            f"{i + 1} · {hits[i]['name']} ({hits[i]['confidence']:.1%})"
        ),
        key="confirm_" + str(token),
    )
    if st.button(
        "Attach & Reroute", type="primary", disabled=not confirmed, width="stretch"
    ):
        reroute(segment, [hits[i]["name"] for i in confirmed])
        st.rerun()


st.markdown("##### WASHINGTON, D.C.  /  GOLDEN TRIANGLE")
st.title("AccessPath AI")
st.warning(
    "Research prototype — user-assigned / EXIF-snapped photo locations; not validated for real-world mobility navigation. Ramp detection is unsupported and excluded in v1."
)
workspace, about = st.tabs(["Route explorer", "Model & limitations"])
with workspace:
    left, right = st.columns([2, 1], gap="large")
    with left:
        a, b = st.columns(2)
        network = a.selectbox(
            "Network", list(networks()), key="network", on_change=reset
        )
        graph = networks()[network]
        state.setdefault("pins", {})
        state.setdefault("closed", set())
        state.setdefault("profile", "Manual wheelchair")
        for k, v in PROFILES[state.profile].items():
            state.setdefault(k, float(v) if k == "max_grade" else v)
        b.selectbox(
            "Mobility profile", list(PROFILES), key="profile", on_change=set_profile
        )
        with st.expander("Preferences & confirmed penalties"):
            st.checkbox(
                "Avoid mapped stairs and raised kerbs",
                key="step_free",
                on_change=forget_change,
            )
            st.checkbox("Prefer smooth surfaces", key="smooth", on_change=forget_change)
            st.number_input(
                "Maximum estimated grade (%)",
                0.0,
                100.0,
                step=0.5,
                key="max_grade",
                on_change=forget_change,
            )
            for k in ("step", "stair"):
                st.number_input(
                    k.title() + " penalty (m equivalent)",
                    0,
                    3000,
                    PHOTO_COST[k],
                    step=10,
                    key=k + "_cost",
                    on_change=forget_change,
                )
            st.caption(
                "One charge per confirmed class per segment. Grab bars add zero. Network changes clear this scenario."
            )
        planner = route_planner()
        nodes = list(graph["nodes"])
        a, b = st.columns(2)
        for col, label, key, default in zip(
            (a, b),
            ("A · Start", "B · Destination"),
            ("origin", "destination"),
            graph["default"],
        ):
            col.selectbox(
                label,
                nodes,
                index=nodes.index(default),
                format_func=point_name,
                key=key,
                on_change=forget_change,
            )
        st.radio(
            "Active route",
            list(TITLES),
            index=2,
            horizontal=True,
            key="mode",
            format_func=TITLES.get,
        )
        routes = planner.compare(
            state.origin, state.destination, current(), state.closed
        )
        st.button("Clear pinned barriers / Reset", on_click=reset)
        message_area = st.container()
        map_area = st.container()
    with right:
        config = {
            k: setting(k)
            for k in (
                "ACCESSPATH_MODEL_PATH",
                "ACCESSPATH_MODEL_URL",
                "ACCESSPATH_HF_REPO",
                "ACCESSPATH_HF_FILENAME",
                "ACCESSPATH_MODEL_SHA256",
            )
        }
        try:
            model = detector(config)
        except Exception:
            model = None
            st.info(
                "Detector unavailable. Configure a verified ONNX file via ACCESSPATH_MODEL_PATH or ACCESSPATH_MODEL_URL. Map and assistant are available."
            )
        photo_panel()
        st.divider()
        st.subheader("Route assistant")
        st.caption(
            "Try “Avoid stairs and prefer verified sidewalks”, “Compare routes” or “Inspect segment 4638”."
        )
        if routes[state.mode] and routes[state.mode]["ids"]:
            st.caption(
                "Try “Simulate closing segment "
                + routes[state.mode]["ids"][0]
                + "”. Reopen with “Reopen segment” and the ID."
            )
        with st.form("assistant"):
            st.text_input("Route request", key="question", max_chars=800)
            st.form_submit_button("Apply request", on_click=ask)
        if state.get("inspection"):
            st.json(state.inspection, expanded=2)
    with message_area:
        if state.get("notice"):
            st.info(state.notice)
        previous = None
        if state.get("change"):
            old, key, action = state.change
            previous = old[state.mode]
            st.write(
                explain_change(
                    planner,
                    state.origin,
                    state.destination,
                    current(),
                    state.closed,
                    state.mode,
                    previous,
                    routes[state.mode],
                    key,
                    action,
                )
            )
    with map_area:
        if "names" in graph:
            st.caption(
                "Nearby intersections are approximate. Only shared OSM nodes connect paths. Street observations are available in Street explorer."
            )
        else:
            st.caption(
                "Street-level proxy with historical reports. Use Sidewalks & crossings for pedestrian topology."
            )
        st_folium(
            render(
                graph,
                state.origin,
                state.destination,
                routes,
                state.mode,
                state.get("selection"),
                state.pins,
                state.closed,
                previous,
            ),
            height=430,
            use_container_width=True,
            returned_objects=[],
            key="dc_" + network,
        )
        st.caption(
            "Solid = active · slate = shortest · orange = barrier-aware · teal = evidence-aware · gold = selected · red = pinned/closed · purple dashed = previous"
        )
        baseline = routes["distance"]
        for col, (mode, route) in zip(st.columns(3), routes.items()):
            with col.container(border=True):
                st.markdown("**" + TITLES[mode] + "**")
                if route is None:
                    st.write("No connected route under these restrictions.")
                    continue
                detour = (
                    100 * (route["meters"] / baseline["meters"] - 1)
                    if baseline["meters"]
                    else 0
                )
                st.metric("Distance", f"{route['meters']:.1f} m")
                st.write(f"{route['cost']:.1f} m score · {detour:+.1f}% detour")
                st.caption(
                    f"{route['adverse']} adverse reports · {route['excluded_on_profile']} exclusions traversed · {len(route['confirmed'])} pinned segments · {route['flagged']} uncertain"
                )
                if state.get("change") and old[mode]:
                    prior = old[mode]
                    prior_detour = (
                        100 * (prior["meters"] / old["distance"]["meters"] - 1)
                        if old["distance"]["meters"]
                        else 0
                    )
                    st.write(
                        f"Previously {prior['meters']:.1f} m · {prior['cost']:.1f} score"
                    )
                    st.caption(
                        f"Change {route['meters'] - prior['meters']:+.1f} m · {route['cost'] - prior['cost']:+.1f} score · {detour - prior_detour:+.1f} pp detour"
                    )
        if state.pins or state.closed:
            st.write(
                "Confirmed barriers",
                state.pins,
                "Simulated closures",
                sorted(state.closed),
            )
        for mode, route in routes.items():
            if route:
                with st.expander(TITLES[mode] + f" · {len(route['ids'])} segments"):
                    st.write(route["explanation"])
                    st.write(
                        f"Mapped penalty {route['existing_cost']:.1f} m · confirmed {route['photo_cost']:.1f} m · uncertainty {route['uncertainty_cost']:.1f} m"
                    )
                    st.dataframe(
                        [
                            dict(
                                segment=k,
                                way=graph["edges"][k]["way"],
                                meters=round(graph["edges"][k]["meters"], 1),
                                flags=", ".join(d["flags"]),
                                confirmed=", ".join(d["confirmed"]),
                                reports=d["adverse"],
                                exclusions=", ".join(d["exclusions"]),
                            )
                            for k, d in zip(route["ids"], route["details"])
                        ],
                        hide_index=True,
                    )
                    st.json(route, expanded=False)
with about:
    st.header("How the prototype works")
    st.write(
        "YOLOv8s → human confirmation → GPS or manual assignment → A* on mapped segments. Confirmations and closures are session-local. Photos are processed on the server in memory."
    )
    st.table(
        [
            {"Feature": k, "Default cost": v}
            for k, v in [
                ("Step", "+180 m"),
                ("Stair", "+400 m"),
                ("Grab bar", "0 m"),
                ("Ramp", "Filtered"),
                ("Uncertainty", "+25% of length per flag"),
                (
                    "Rough OSM surface",
                    "+100% of length or +170% with smooth preference",
                ),
            ]
        ]
    )
    st.write(
        "Historical adverse reports add length × severity/5 × verification (1 or 0.65), maximum per category. Missing severity uses 3. Smooth preference multiplies surface costs by 1.7. Wheelchair restrictions, excessive grades, confirmed severe obstacles and step-free exclusions can remove segments. Shortest respects only closures."
    )
    st.subheader("Detection limits")
    st.write(
        "960px YOLOv8s · Phase 1 held-out mAP@50 0.4444 and mAP@50–95 0.2949 · recall 0.4153. Macro precision 0.7594 includes a +0.25 ramp artifact. Step P/R 0.6315/0.4913, stair 0.7785/0.7232, grab bar 0.6275/0.4468, ramp 1.0/0.0 (22 boxes)."
    )
    st.write(
        "At 0.25 confidence, small-step validation recall was 27.5%. Nine of ten reviewed high-confidence step false positives were look-alikes. Random, geographically unverified splits can miss multiple views such as 91520 and 91521 within validation."
    )
    st.write(
        "Phase 2 three-class validation AP rose from 0.354550 to 0.357104 at 1280px, below the 0.015 gain required. Standalone T4 inference rose from 25.4 to 45.7 ms. Live CPU timing appears with each photo."
    )
    st.markdown(
        "Review examples adapted from [Stolberg, 2022](https://zenodo.org/records/6382090) (CC BY 4.0). Ultralytics YOLOv8s exported to ONNX under the [AGPL licensing terms](https://www.ultralytics.com/license). [Source and notices](https://github.com/GAnirudh2006/AccessPath-AI)."
    )
st.markdown(
    "© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) · ODbL · Historical observations by [Project Sidewalk](https://sidewalk-dc.cs.washington.edu/)"
)
