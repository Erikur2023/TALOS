"""Cursor-on-Target (CoT) XML export of the robot track and mission events (ATAK/WinTAK interop).

Local x,y metres (east, north) are converted to lat/lon with a flat-earth approximation around a
configurable origin (fine for a few km). Output is plain stdlib XML; the UDP sender is never
started by default and is not used by tests.

ASSUMPTION: type "a-f-G-U-C" (friendly / ground / unit / combat) for the robot, and "b-m-p-s-m"
(map point, spot marker) for generic mission events; verify against the CoT type catalogue used by
the target TAK deployment. ASSUMPTION: how="m-g" (machine, GPS-derived) for track points and "h-e"
for operator-style events; ce/le defaults (10 m / 10 m) are placeholders, not measured accuracies.
ASSUMPTION: hae defaults to 0; when hae is None we emit 9999999 (CoT convention for unknown).
Track speed is m/s, course degrees true (clockwise from north).
"""
from __future__ import annotations
import math, socket
from datetime import datetime, timezone, timedelta
import xml.etree.ElementTree as ET

EARTH_R = 6378137.0
ROBOT_TYPE = "a-f-G-U-C"
EVENT_TYPE = "b-m-p-s-m"
UNKNOWN_HAE = 9999999.0


class Origin:
    def __init__(self, lat: float = 48.0, lon: float = 2.0, hae: float = 0.0):
        self.lat, self.lon, self.hae = lat, lon, hae

    def to_ll(self, x: float, y: float):
        """x east, y north (m) -> (lat, lon)."""
        lat = self.lat + math.degrees(y / EARTH_R)
        lon = self.lon + math.degrees(x / (EARTH_R * math.cos(math.radians(self.lat))))
        return lat, lon


def _iso(t: datetime) -> str:
    t = t.astimezone(timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def course_speed(p0, p1, dt: float):
    """Course (deg true, 0=N) and speed (m/s) between two (x,y) points over dt seconds."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    return (math.degrees(math.atan2(dx, dy)) % 360.0), (math.hypot(dx, dy) / dt if dt > 0 else 0.0)


def make_event(uid: str, x: float, y: float, origin: Origin | None = None, when: datetime | None = None,
               stale_s: float = 60.0, type_: str = ROBOT_TYPE, how: str = "m-g", hae: float | None = 0.0,
               ce: float = 10.0, le: float = 10.0, course: float | None = None, speed: float | None = None,
               remarks: str = "", callsign: str | None = None) -> ET.Element:
    origin = origin or Origin()
    when = when or datetime.now(timezone.utc)
    lat, lon = origin.to_ll(x, y)
    ev = ET.Element("event", version="2.0", uid=uid, type=type_, how=how, time=_iso(when),
                    start=_iso(when), stale=_iso(when + timedelta(seconds=stale_s)))
    ET.SubElement(ev, "point", lat=f"{lat:.7f}", lon=f"{lon:.7f}",
                  hae=f"{UNKNOWN_HAE if hae is None else hae:.1f}", ce=f"{ce:.1f}", le=f"{le:.1f}")
    d = ET.SubElement(ev, "detail")
    ET.SubElement(d, "contact", callsign=callsign or uid)
    if course is not None or speed is not None:
        ET.SubElement(d, "track", course=f"{(course or 0.0) % 360.0:.1f}", speed=f"{speed or 0.0:.2f}")
    if remarks:
        ET.SubElement(d, "remarks").text = remarks
    return ev


def to_xml(ev: ET.Element) -> bytes:
    return ET.tostring(ev, encoding="utf-8", xml_declaration=True)


def track_to_cot(track, uid: str = "TALOS-1", origin: Origin | None = None, t0: datetime | None = None,
                 dt: float = 1.0, stale_s: float = 30.0, **kw) -> list:
    """track = sequence of (x, y) sampled every dt s from t0 -> list of CoT events, with course/speed
    derived from consecutive points."""
    t0 = t0 or datetime.now(timezone.utc)
    out = []
    for i, p in enumerate(track):
        if i + 1 < len(track):
            c, s = course_speed(p, track[i + 1], dt)
        elif i > 0:
            c, s = course_speed(track[i - 1], p, dt)
        else:
            c, s = 0.0, 0.0
        out.append(make_event(uid, p[0], p[1], origin, t0 + timedelta(seconds=i * dt), stale_s,
                              course=c, speed=s, **kw))
    return out


def mission_event_to_cot(name: str, x: float, y: float, origin: Origin | None = None, when: datetime | None = None,
                         uid: str | None = None, remarks: str = "", stale_s: float = 600.0) -> ET.Element:
    """Mission event (e.g. LINK_LOST, COVER, TARGET_REACHED) as a spot-marker CoT event."""
    return make_event(uid or f"TALOS-1.{name}", x, y, origin, when, stale_s, type_=EVENT_TYPE, how="h-e",
                      remarks=remarks or name, callsign=name)


def send_udp(events, host: str = "239.2.3.1", port: int = 6969, ttl: int = 1) -> int:
    """Send events as UDP datagrams (default: TAK SA multicast group/port, ASSUMPTION). Never called
    by default. Returns the number of datagrams sent."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, ttl)
        n = 0
        for ev in events:
            s.sendto(to_xml(ev), (host, port))
            n += 1
        return n
    finally:
        s.close()
