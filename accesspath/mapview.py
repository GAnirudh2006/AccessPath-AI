"""Interactive map with separate point, route and selected segment layers."""

import folium
from html import escape

COLORS = {"distance": "#495779", "barriers": "#bd510b", "evidence": "#007566"}
TITLES = {
    "distance": "Shortest",
    "barriers": "Barrier-aware",
    "evidence": "Evidence-aware",
}


def render(g, start, end, routes, mode, selected, pins, closed, previous):
    m = folium.Map(
        tiles="OpenStreetMap", control_scale=True, prefer_canvas=True, zoom_control=True
    )
    extent = [g["nodes"][start][::-1], g["nodes"][end][::-1]]
    if "names" in g:
        folium.PolyLine(
            [[p[::-1] for p in e["points"]] for e in g["edges"].values()],
            color="#516b85",
            weight=1.5,
            opacity=0.32,
            tooltip="Mapped pedestrian network",
        ).add_to(m)

    def draw(keys, color, width, title, dash=None):
        if keys:
            folium.PolyLine(
                [[p[::-1] for p in g["edges"][k]["points"]] for k in keys],
                color=color,
                weight=width,
                opacity=0.95,
                dash_array=dash,
                tooltip=title,
            ).add_to(m)

    for key in [k for k in routes if k != mode] + [mode]:
        if routes[key]:
            draw(
                routes[key]["ids"],
                COLORS[key],
                6 if key == mode else 4,
                TITLES[key],
                None if key == mode else "6 7",
            )
            extent.extend(g["nodes"][n][::-1] for n in routes[key]["nodes"])
    if previous:
        draw(previous["ids"], "#8139a8", 3, "Previous route", "5 8")
        extent.extend(g["nodes"][n][::-1] for n in previous["nodes"])
    if selected:
        draw([selected], "#e6a000", 9, "Selected " + selected)
        extent.extend(p[::-1] for p in g["edges"][selected]["points"])
    for k in set(pins) | set(closed):
        points = g["edges"][k]["points"]
        middle = [sum(v) / len(points) for v in zip(*points)]
        text = f"{k} · " + ", ".join(
            [*pins.get(k, []), *(["closed"] if k in closed else [])]
        )
        draw([k], "#b62045", 6, text)
        folium.CircleMarker(
            middle[::-1],
            radius=8,
            color="white",
            fill=True,
            fill_color="#b62045",
            fill_opacity=1,
            tooltip=escape(text),
        ).add_to(m)
        extent.append(middle[::-1])
    for label, node, color in [("A", start, "#12395a"), ("B", end, "#007566")]:
        icon = folium.DivIcon(
            icon_size=(30, 30),
            icon_anchor=(15, 15),
            html=f'<div style="background:{color};color:white;border:2px solid white;border-radius:50%;text-align:center;font:bold 16px/26px sans-serif">{label}</div>',
        )
        folium.Marker(
            g["nodes"][node][::-1],
            icon=icon,
            tooltip="Start" if label == "A" else "Destination",
        ).add_to(m)
    m.fit_bounds(extent, padding=(30, 30), max_zoom=18)
    return m
