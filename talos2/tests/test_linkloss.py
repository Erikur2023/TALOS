from talos_app.linkloss import (LinkLossFSM, LinkConfig, simulate, NOMINAL, DEGRADED, AUTONOMOUS, COVER,
                                LINK_RESTORED)


def run(f, t0, t1, q, hb, dt=0.5):
    t = t0
    while t < t1:
        f.update(t, q, hb and abs(t - round(t)) < 1e-9)
        t += dt


def test_nominal_stays_nominal():
    f = LinkLossFSM()
    run(f, 0, 30, 0.95, True)
    assert f.state == NOMINAL and not f.events


def test_full_chain_and_restore():
    f = LinkLossFSM()
    run(f, 0, 5, 0.9, True)
    run(f, 5, 20, 0.05, False)
    assert f.state == AUTONOMOUS
    run(f, 20, 60, 0.05, False)
    assert f.state == COVER
    run(f, 60, 140, 0.05, False)
    assert [e["to"] for e in f.events][:4] == [DEGRADED, AUTONOMOUS, COVER, "RETURN"]
    assert f.state == "RETURN"
    run(f, 140, 150, 0.95, True)
    assert LINK_RESTORED in [e["to"] for e in f.events]
    assert f.state == NOMINAL


def test_hysteresis_no_flapping():
    f = LinkLossFSM()
    run(f, 0, 3, 0.9, True)
    run(f, 3, 6, 0.3, True)          # bad quality, heartbeat fine
    assert f.state == DEGRADED
    run(f, 6, 12, 0.6, True)         # between q_degrade and q_recover: stays DEGRADED
    assert f.state == DEGRADED
    run(f, 12, 14, 0.9, True)        # good but shorter than recover_hold
    assert f.state == DEGRADED
    run(f, 14, 20, 0.9, True)
    assert f.state == NOMINAL


def test_short_glitch_ignored():
    f = LinkLossFSM()
    f.update(0.0, 0.9, True)
    f.update(1.0, 0.1, True)         # single bad sample < degrade_hold
    f.update(1.5, 0.9, True)
    assert f.state == NOMINAL


def test_queue_and_flush_priority():
    f = LinkLossFSM()
    assert f.send(0, "tm")[0] == "sent"
    run(f, 0, 6, 0.0, False)
    assert f.state != NOMINAL
    f.send(7, "tm1"); f.send(8, "alert", priority=5); f.send(9, "tm2")
    assert len(f.queue) == 3
    out = f.flush()
    assert [m.kind for m in out] == ["alert", "tm1", "tm2"] and not f.queue


def test_queue_bounded():
    f = LinkLossFSM(LinkConfig(queue_max=3))
    run(f, 0, 6, 0.0, False)
    for i in range(6):
        f.send(10 + i, f"m{i}")
    assert len(f.queue) == 3 and f.dropped == 3


def test_simulate_deterministic_and_flushes():
    a = simulate([(20, 60, 0.95)], duration=120, seed=3)
    b = simulate([(20, 60, 0.95)], duration=120, seed=3)
    assert a == b
    assert a["final_state"] == NOMINAL
    assert len(a["flushed"]) == 1 and a["flushed"][0]["n"] > 5
    states = {p["state"] for p in a["timeline"]}
    assert {NOMINAL, DEGRADED, AUTONOMOUS, LINK_RESTORED} <= states


def test_simulate_no_jam():
    r = simulate([], duration=30)
    assert r["events"] == [] and r["flushed"] == [] and r["dropped"] == 0
