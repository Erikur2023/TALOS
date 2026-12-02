"""Link-loss state machine for the robot under electronic warfare (jamming).

States: NOMINAL -> DEGRADED -> AUTONOMOUS -> COVER -> RETURN, then LINK_RESTORED -> NOMINAL.
Driven by link-quality samples (0..1) and the age of the last heartbeat. Hysteresis: entering a
worse state needs the link to be bad for `degrade_hold_s`; leaving needs it to be good
(quality >= q_recover AND fresh heartbeat) for `recover_hold_s`, with q_recover > q_degrade.
Messages produced while the link is not NOMINAL go into a bounded store-and-forward queue and are
flushed (priority first, then FIFO) on LINK_RESTORED.

ASSUMPTION: every threshold/timer default below is a placeholder to be tuned on a real radio
(not measured). Quality is assumed to be a normalised 0..1 metric (e.g. scaled RSSI/PER).
ASSUMPTION: COVER = stop and hold a concealed position; RETURN = go back to the last point where
the link was good. Those behaviours are executed by the planner, not by this module.
Pure python + numpy, no network, no wall clock: time is always passed in (deterministic).
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from collections import deque
import numpy as np

NOMINAL, DEGRADED, AUTONOMOUS, COVER, RETURN, LINK_RESTORED = (
    "NOMINAL", "DEGRADED", "AUTONOMOUS", "COVER", "RETURN", "LINK_RESTORED")


@dataclass
class LinkConfig:
    q_degrade: float = 0.5      # below -> link considered bad
    q_recover: float = 0.7      # at/above (with fresh heartbeat) -> link considered good (hysteresis gap)
    hb_fresh_s: float = 3.0     # heartbeat age <= this counts as fresh
    hb_degrade_s: float = 3.0   # heartbeat age > this counts as bad
    hb_auto_s: float = 8.0      # heartbeat age > this (while DEGRADED) -> AUTONOMOUS
    degrade_hold_s: float = 1.0
    recover_hold_s: float = 3.0
    cover_after_s: float = 20.0   # time in AUTONOMOUS before COVER
    return_after_s: float = 40.0  # time in COVER before RETURN
    restored_dwell_s: float = 1.0
    queue_max: int = 256


@dataclass
class Msg:
    t: float
    kind: str
    payload: dict = field(default_factory=dict)
    priority: int = 0


class LinkLossFSM:
    def __init__(self, cfg: LinkConfig | None = None, t0: float = 0.0):
        self.cfg = cfg or LinkConfig()
        self.state = NOMINAL
        self.t_state = t0
        self.last_hb = t0
        self.quality = 1.0
        self.queue: deque = deque()
        self.dropped = 0
        self.events: list = []
        self._bad_since = None
        self._good_since = None

    def heartbeat(self, t: float):
        self.last_hb = t

    def _go(self, t, new, why):
        self.events.append({"t": t, "from": self.state, "to": new, "why": why})
        self.state, self.t_state = new, t
        self._bad_since = self._good_since = None

    def update(self, t: float, quality: float | None = None, heartbeat: bool = False):
        """Feed one sample at time t. Returns the (possibly new) state."""
        c = self.cfg
        if heartbeat:
            self.last_hb = t
        if quality is not None:
            self.quality = float(quality)
        age = t - self.last_hb
        good = self.quality >= c.q_recover and age <= c.hb_fresh_s
        bad = self.quality < c.q_degrade or age > c.hb_degrade_s
        s = self.state
        dwell = t - self.t_state
        if s == LINK_RESTORED:
            if dwell >= c.restored_dwell_s:
                self._go(t, NOMINAL, "restored dwell elapsed")
            return self.state
        if s == NOMINAL:
            if bad:
                if self._bad_since is None:
                    self._bad_since = t
                if t - self._bad_since >= c.degrade_hold_s:
                    self._go(t, DEGRADED, f"q={self.quality:.2f} hb_age={age:.1f}s")
            else:
                self._bad_since = None
            return self.state
        # degraded or worse: look for recovery first
        if good:
            if self._good_since is None:
                self._good_since = t
            if t - self._good_since >= c.recover_hold_s:
                self._go(t, NOMINAL if s == DEGRADED else LINK_RESTORED, "link good (hysteresis hold met)")
                return self.state
        else:
            self._good_since = None
        if s == DEGRADED and age > c.hb_auto_s:
            self._go(t, AUTONOMOUS, f"heartbeat lost {age:.1f}s")
        elif s == AUTONOMOUS and dwell >= c.cover_after_s:
            self._go(t, COVER, "autonomous timeout, take cover")
        elif s == COVER and dwell >= c.return_after_s:
            self._go(t, RETURN, "cover timeout, return to last good-link point")
        return self.state

    def send(self, t: float, kind: str, payload: dict | None = None, priority: int = 0):
        """Returns ('sent', msg) when NOMINAL, else ('queued', msg)."""
        m = Msg(t, kind, payload or {}, priority)
        if self.state == NOMINAL:
            return "sent", m
        if len(self.queue) >= self.cfg.queue_max:
            victim = min(self.queue, key=lambda x: (x.priority, x.t))  # drop oldest lowest-priority
            self.queue.remove(victim)
            self.dropped += 1
        self.queue.append(m)
        return "queued", m

    def flush(self) -> list:
        """Drain the queue: higher priority first, then oldest first."""
        out = sorted(self.queue, key=lambda x: (-x.priority, x.t))
        self.queue.clear()
        return out


def simulate(jam_schedule, duration: float = 120.0, dt: float = 0.5, msg_period: float = 2.0,
             cfg: LinkConfig | None = None, seed: int = 0, noise: float = 0.05):
    """Deterministic simulation. jam_schedule = [(t_start, t_end, jam_level 0..1), ...].
    quality = clip(1 - jam + noise); a 1 Hz heartbeat is received only if quality > 0.15 and a seeded
    draw < quality. A telemetry message is generated every msg_period s. On entering LINK_RESTORED the
    queue is flushed. Returns dict(timeline, events, flushed, sent, dropped, final_state, config)."""
    rng = np.random.default_rng(seed)
    fsm = LinkLossFSM(cfg)
    timeline, flushed, sent = [], [], 0
    n = int(round(duration / dt))
    next_msg, next_hb = 0.0, 0.0
    for i in range(n + 1):
        t = round(i * dt, 6)
        jam = max([lvl for a, b, lvl in jam_schedule if a <= t < b], default=0.0)
        q = float(np.clip(1.0 - jam + rng.normal(0, noise), 0.0, 1.0))
        hb = False
        if t >= next_hb:
            next_hb += 1.0
            hb = bool(q > 0.15 and rng.random() < q)
        prev = fsm.state
        fsm.update(t, q, hb)
        if fsm.state == LINK_RESTORED and prev != LINK_RESTORED:
            fl = fsm.flush()
            flushed.append({"t": t, "n": len(fl), "kinds": [m.kind for m in fl]})
        if t >= next_msg:
            next_msg += msg_period
            res, _ = fsm.send(t, "telemetry", {"i": i}, priority=0)
            sent += res == "sent"
        timeline.append({"t": t, "quality": round(q, 3), "state": fsm.state, "queue": len(fsm.queue)})
    return {"timeline": timeline, "events": fsm.events, "flushed": flushed, "sent": sent,
            "dropped": fsm.dropped, "final_state": fsm.state, "config": asdict(fsm.cfg)}
