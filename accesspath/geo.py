"""Coordinates use longitude, latitude throughout, including GPS return values."""

from math import cos, radians, isfinite
from .data import meters


def gps(image):
    def decimal(dms, ref, allowed, limit):
        if isinstance(ref, bytes):
            ref = ref.decode("ascii")
        if ref not in allowed or len(dms) != 3:
            raise ValueError
        degree, minute, second = map(float, dms)
        value = degree + minute / 60 + second / 3600
        if not (
            0 <= minute < 60
            and 0 <= second < 60
            and 0 <= degree
            and 0 <= value <= limit
        ):
            raise ValueError
        return value if ref == allowed[0] else -value

    try:
        tags = image.getexif().get_ifd(34853)
        return decimal(tags[4], tags[3], ("E", "W"), 180), decimal(
            tags[2], tags[1], ("N", "S"), 90
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        ArithmeticError,
        OSError,
        SyntaxError,
    ):
        return None


def project(point, a, b):
    scale = cos(radians(point[1]))
    dx, dy = (b[0] - a[0]) * scale, b[1] - a[1]
    dot = (point[0] - a[0]) * scale * dx + (point[1] - a[1]) * dy
    t = min(1, max(0, dot / (dx * dx + dy * dy or 1)))
    return [a[i] + t * (b[i] - a[i]) for i in (0, 1)]


def snap(graph, point):
    if point is None:
        return None, "No usable GPS tags found. Choose a segment manually."
    x, y = point
    west, south, east, north = graph["bounds"]
    if not (isfinite(x) and isfinite(y) and west <= x <= east and south <= y <= north):
        return (
            None,
            "Photo GPS is outside the D.C. Golden Triangle map. Choose a segment manually.",
        )
    distance, key = min(
        (meters(point, project(point, a, b)), k)
        for k, e in graph["edges"].items()
        for a, b in zip(e["points"], e["points"][1:])
    )
    return (
        key,
        f"GPS suggests segment {key}, {distance:.1f} m away. Check the location before attaching.",
    )
