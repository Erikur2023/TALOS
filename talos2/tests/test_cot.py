import math
from datetime import datetime, timezone
import xml.etree.ElementTree as ET
from unittest import mock
from talos_app import cot

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_event_schema():
    ev = cot.make_event("TALOS-1", 100.0, 200.0, cot.Origin(48.0, 2.0), T0, course=45, speed=1.5, remarks="hi")
    root = ET.fromstring(cot.to_xml(ev))
    assert root.tag == "event" and root.get("version") == "2.0" and root.get("type") == "a-f-G-U-C"
    for a in ("uid", "time", "start", "stale", "how"):
        assert root.get(a)
    assert root.get("time") == "2026-01-01T12:00:00.000Z" and root.get("stale") == "2026-01-01T12:01:00.000Z"
    p = root.find("point")
    assert all(p.get(k) is not None for k in ("lat", "lon", "hae", "ce", "le"))
    tr = root.find("detail/track")
    assert tr.get("course") == "45.0" and tr.get("speed") == "1.50"
    assert root.find("detail/remarks").text == "hi"


def test_local_to_latlon():
    o = cot.Origin(48.0, 2.0)
    assert o.to_ll(0, 0) == (48.0, 2.0)
    lat, lon = o.to_ll(0, 111.19)       # ~0.001 deg north
    assert abs(lat - 48.001) < 2e-5 and lon == 2.0
    lat, lon = o.to_ll(1000, 0)
    assert abs(lon - 2.0 - 1000 / (111319.5 * math.cos(math.radians(48)))) < 1e-4


def test_track_course_speed():
    evs = cot.track_to_cot([(0, 0), (0, 2), (2, 2)], origin=cot.Origin(), t0=T0, dt=1.0)
    t = [e.find("detail/track") for e in evs]
    assert float(t[0].get("course")) == 0.0 and float(t[0].get("speed")) == 2.0
    assert abs(float(t[1].get("course")) - 90.0) < 1e-6
    assert len(evs) == 3 and evs[2].get("time") > evs[0].get("time")


def test_mission_event_and_unknown_hae():
    ev = cot.mission_event_to_cot("LINK_LOST", 5, 5, when=T0)
    assert ev.get("type") == cot.EVENT_TYPE and ev.find("detail/contact").get("callsign") == "LINK_LOST"
    e2 = cot.make_event("u", 0, 0, when=T0, hae=None)
    assert e2.find("point").get("hae") == "9999999.0"


def test_udp_sender_mocked():
    evs = cot.track_to_cot([(0, 0), (1, 1)], t0=T0)
    with mock.patch("talos_app.cot.socket.socket") as S:
        n = cot.send_udp(evs, host="127.0.0.1", port=9)
    assert n == 2 and S.return_value.sendto.call_count == 2 and S.return_value.close.called
