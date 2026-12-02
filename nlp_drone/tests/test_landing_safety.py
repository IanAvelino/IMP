"""Landing safety without SITL: a stand-in Drone whose ArduPilot never disarms by itself (2026-11-25: the land
detector never fired on the tether, and the program exited leaving the motors idling on the floor)."""
import time
import pytest

from nlp_drone import vehicle
from nlp_drone.vehicle import Drone


def fake_drone(height_m, monkeypatch):
    monkeypatch.setattr(vehicle, "GROUND_DISARM_S", 0.3)
    monkeypatch.setattr(vehicle, "LAND_TIMEOUT_S", 1.5)
    d = Drone.__new__(Drone)                      # no connection: only the landing logic is exercised
    d.log = lambda *a: None
    d.armed, d.mode, d.last_text, d.ever_armed = True, "GUIDED", "", True
    d.roll = d.pitch = 0.0
    d.range_m, d.range_t, d.range_ground = height_m, time.time(), 0.0
    d.target_height, d.kills = 0.3, []
    d._rng_src2 = False                           # no EKF source-set switching in the stand-in
    d.climb_ms, d.motor_max, d.motor_t = 0.0, 1150, time.time()

    def update(duration=0.1):
        time.sleep(min(duration, 0.02))
        d.range_t = d.motor_t = time.time()       # the rangefinder and motor outputs keep reporting
    def kill():
        d.kills.append(time.time())
        d.armed = False
    def set_mode(name):
        d.mode = name
    d._update, d.kill, d.set_mode = update, kill, set_mode
    return d


def test_land_stops_the_motors_when_armed_on_the_floor(monkeypatch):
    d = fake_drone(0.02, monkeypatch)
    assert d.land() == {"landed": True}
    assert d.kills and not d.armed


def test_land_resting_tilted_with_motors_idle_is_disarmed(monkeypatch):
    """Evening 2026-11-25: came to rest tilted on a tether line, rangefinder 9 cm, motors idling for ~100 s."""
    d = fake_drone(0.09, monkeypatch)
    d.motor_max = 1180
    assert d.land() == {"landed": True}
    assert d.kills and not d.armed


def test_land_low_but_motors_working_is_not_disarmed(monkeypatch):
    """Still descending/hovering low (motors well above idle): never cut the motors."""
    d = fake_drone(0.09, monkeypatch)
    d.motor_max = 1500
    with pytest.raises(TimeoutError):
        d.land()
    assert not d.kills and d.armed


def test_land_in_the_air_is_not_force_disarmed(monkeypatch):
    """Never cut the motors above the floor: a landing that stalls in the air must raise, not disarm."""
    d = fake_drone(0.30, monkeypatch)
    with pytest.raises(TimeoutError):
        d.land()
    assert not d.kills and d.armed


def test_safe_stop_on_exit(monkeypatch):
    d = fake_drone(0.02, monkeypatch)
    d.m = None                                    # must not be needed on the floor
    assert d.safe_stop() == "motors stopped on the floor"
    assert not d.armed
    d2 = fake_drone(0.02, monkeypatch)
    d2.armed = False
    assert d2.safe_stop() == "disarmed" and not d2.kills


# ---------- drift damping in the slow take-off (no SITL: SITL's quad leaves the floor too fast to drift) ----------
import math


def _angles(q):
    w, x, y, z = q
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    return roll, pitch


def damped(vx, vy, yaw_deg=0.0, height=0.2, samples=20):
    from nlp_drone.vehicle import ML
    d = Drone.__new__(Drone)
    d.vx, d.vy, d.yaw = vx, vy, math.radians(yaw_deg)
    d.ekf_flags, d._drift_v = ML.EKF_VELOCITY_HORIZ, (0.0, 0.0)
    d._rng_src2 = False                           # standard SITL-like config: flow always in use
    d.height_m = lambda: height
    q = None
    for _ in range(samples):                       # let the velocity filter settle
        q = d._damped_attitude(d.yaw)
    return _angles(q)


def test_drift_damping_tilts_against_the_drift():
    roll, pitch = damped(0.2, 0.0)                 # drifting forward (north, facing north)
    assert pitch > 1.0 and abs(roll) < 0.1         # nose up (ArduPilot: + pitch = nose up) to brake
    roll, pitch = damped(0.0, 0.2)                 # drifting right (east)
    assert roll < -1.0 and abs(pitch) < 0.1        # roll left to brake
    roll, pitch = damped(0.0, 0.2, yaw_deg=90)     # facing east and drifting east = forward
    assert pitch > 1.0 and abs(roll) < 0.1


def test_drift_damping_waits_for_the_flow_source_set():
    """With source sets configured, the flow is only in use after the switch to set 2: no damping before."""
    from nlp_drone.vehicle import ML, BARO_SOURCE_SET, RANGEFINDER_SOURCE_SET
    d = Drone.__new__(Drone)
    d.vx, d.vy, d.yaw, d.ekf_flags, d._drift_v = 0.3, 0.0, 0.0, ML.EKF_VELOCITY_HORIZ, (0.0, 0.0)
    d.height_m = lambda: 0.2
    d._rng_src2, d.source_set = True, BARO_SOURCE_SET
    assert _angles(d._damped_attitude(0.0)) == pytest.approx((0.0, 0.0), abs=1e-6)
    d.source_set = RANGEFINDER_SOURCE_SET
    for _ in range(20):
        q = d._damped_attitude(0.0)
    assert _angles(q)[1] > 1.0


def test_drift_damping_is_limited_and_off_near_the_floor():
    from nlp_drone.vehicle import DRIFT_DAMP_MAX_DEG
    roll, pitch = damped(-3.0, 3.0)                # fast drift: capped
    assert abs(pitch) <= DRIFT_DAMP_MAX_DEG + 1e-6 and abs(roll) <= DRIFT_DAMP_MAX_DEG + 1e-6
    roll, pitch = damped(0.5, 0.5, height=0.01)    # sensor too close to the floor: level
    assert abs(roll) < 1e-6 and abs(pitch) < 1e-6


# ---------- EKF position resets (2026-11-28: z jumped 1.0 m at the hand-over, the target stayed in the old frame) ----------
from types import SimpleNamespace


def _pos(t, z, vz=0.0, x=0.0, y=0.0):
    return SimpleNamespace(time_boot_ms=int(t * 1000), x=x, y=y, z=z, vx=0.0, vy=0.0, vz=vz)


def reset_drone():
    d = Drone.__new__(Drone)
    d.log, d.armed, d.mode = (lambda *a: None), True, "GUIDED"
    d.floor_z, d._tgt, d._last_pos, d.sent = 0.0, (0.0, 0.0, -0.3, 0.0), None, []
    d._goto = lambda x, y, z, yaw: (d.sent.append((x, y, z)), setattr(d, "_tgt", (x, y, z, yaw)))
    return d


def test_ekf_height_reset_moves_the_target_with_it():
    d = reset_drone()
    d._check_ekf_reset(_pos(10.0, -0.74))
    d._check_ekf_reset(_pos(10.1, +0.28))            # the real 2026-11-28 step: +1.02 m in one sample
    assert d._tgt[2] == pytest.approx(-0.3 + 1.02) and d.sent        # target re-sent, still 0.3 m above the floor
    assert d.floor_z == pytest.approx(1.02)


def test_real_movement_is_not_a_reset():
    d = reset_drone()
    d._check_ekf_reset(_pos(10.0, -0.30, vz=-0.5))
    d._check_ekf_reset(_pos(10.1, -0.35, vz=-0.5))   # climbing 0.5 m/s: the step matches the velocity
    d._check_ekf_reset(_pos(12.0, -1.30, vz=-0.5))   # 1.9 s link gap: not judged
    assert d._tgt[2] == -0.3 and not d.sent and d.floor_z == 0.0


# ---------- hand-over waits for the EKF height to settle (2026-11-29: it slid 0.25 m over ~2 s after the switch) ----------
def settling_drone(slide_s, slide_m=0.25):
    d = Drone.__new__(Drone)
    d.log, d.floor_z, d.sends = (lambda *a: None), -0.2, 0
    d.armed, d.mode, d.last_text = True, "GUIDED_NOGPS", ""
    d._rng_src2, d.range_t, d.range_m = True, time.time(), 0.13
    t0 = time.time()
    d.height_m = lambda: 0.13                              # holding height: the rangefinder stays put...
    def update(duration=0.1):
        time.sleep(min(duration, 0.05))
        d.range_t = time.time()
        frac = min(1.0, (time.time() - t0) / slide_s) if slide_s else 1.0
        d.z = -0.45 + slide_m * frac - 0.13               # ...while the EKF z slides onto it, then stops
    d._update, d._check_upright = update, (lambda: None)
    update()
    return d


def test_handover_waits_while_the_ekf_height_slides():
    d = settling_drone(slide_s=1.5)
    waited = d._wait_ekf_height_settled(lambda: None)
    assert 1.5 <= waited < vehicle.FLOOR_SETTLE_MAX_S, f"handed over after {waited:.1f} s, during the slide"
    assert d.floor_z is None                              # the floor is learned afresh from the settled height


def test_handover_does_not_wait_when_already_settled():
    d = settling_drone(slide_s=0)
    assert d._wait_ekf_height_settled(lambda: None) < 1.0


def test_handover_wait_is_capped():
    d = settling_drone(slide_s=30, slide_m=3.0)           # never settles
    waited = d._wait_ekf_height_settled(lambda: None)
    assert vehicle.FLOOR_SETTLE_MAX_S <= waited < vehicle.FLOOR_SETTLE_MAX_S + 0.5


def test_handover_wait_stops_if_still_climbing():
    d = settling_drone(slide_s=30, slide_m=3.0)
    d.height_m = lambda: 0.45                             # above HANDOVER_MAX_ALT_M: hand over now, don't abort
    assert d._wait_ekf_height_settled(lambda: None) < 0.5


def test_fence_landing_during_the_handover_wait_stops_the_take_off(monkeypatch):
    """2026-11-29: the altitude fence switched to LAND during the wait; the program must not carry on (or switch the
    drone back to GUIDED over ArduPilot's own landing)."""
    d = settling_drone(slide_s=30, slide_m=3.0)
    landed = []
    d._wait_disarmed = lambda timeout, what, each=None: landed.append(what)
    d.mode = "LAND"
    with pytest.raises(RuntimeError, match="switched to LAND"):
        d._wait_ekf_height_settled(lambda: None)
    assert landed                                         # waited for ArduPilot's landing to finish
    d.mode, d.armed = "GUIDED_NOGPS", False
    with pytest.raises(RuntimeError, match="disarmed"):
        d._wait_ekf_height_settled(lambda: None)


def test_take_off_refused_with_a_stale_floor_height():
    d = Drone.__new__(Drone)
    d.armed, d.z, d.source_set, d.floor_z = False, -0.99, 1, None
    d.ensure_origin = d._use_source_set = d._update = lambda *a: None
    with pytest.raises(RuntimeError, match="restart it"):
        d.takeoff(0.3)


def test_hold_keeps_the_move_target():
    """2026-11-29: hold after a move re-targeted the current position (7.8 cm short) instead of the move's target."""
    d = Drone.__new__(Drone)
    d.x, d.y, d.z, d.yaw, d.target_height, d.floor_z = 0.12, 0.0, -0.3, 0.0, None, None
    d._tgt, sent = (0.2, 0.0, -0.3, 0.0), []
    d._goto = lambda x, y, z, yaw: sent.append((x, y, z, yaw))
    d.hold(0)
    assert sent == [(0.2, 0.0, -0.3, 0.0)]
    d._tgt = None                                         # nothing commanded yet: hold where it is
    d.hold(0)
    assert sent[-1] == (0.12, 0.0, -0.3, 0.0)


def hh_drone(height):
    d = Drone.__new__(Drone)
    d.target_height, d._rotating, d.mode, d._hh_t = 0.3, False, "GUIDED", 0.0
    d.range_m, d.range_t, d.floor_z = height, time.time(), 0.27
    d.height_m = lambda: height
    d._tgt, d.sent = (0.0, 0.0, -0.03, 0.0), []
    d._goto = lambda x, y, z, yaw: (d.sent.append(z), setattr(d, "_tgt", (x, y, z, yaw)))
    d._hh_prev = (time.time() - 0.3, height)              # steady at this height for the last 0.3 s
    return d


def test_height_hold_steers_by_the_rangefinder():
    """2026-11-29: GUIDED sat 0.13 m above a correctly placed target (EKF vz bias): the hold must lower the target."""
    d = hh_drone(0.43)
    d._height_hold()
    step = min(vehicle.HEIGHT_HOLD_STEP_M, vehicle.HEIGHT_HOLD_GAIN * (0.43 - 0.3))
    assert d.sent == [pytest.approx(-0.03 + step)]                            # NED: + = lower
    d = hh_drone(0.20)                                    # too low: target up
    d._height_hold()
    assert d.sent[0] < -0.03
    d = hh_drone(0.31)                                    # within the deadband: leave it
    d._height_hold()
    assert not d.sent


def test_height_hold_correction_is_bounded():
    d = hh_drone(1.0)
    for _ in range(20):
        d._hh_t, d._hh_prev = 0.0, (time.time() - 0.3, 1.0)
        d._height_hold()
    base = 0.27 - 0.3
    assert d._tgt[2] == pytest.approx(base + vehicle.HEIGHT_HOLD_MAX_OFFSET_M)


def test_height_hold_does_not_wind_up_while_climbing():
    d = hh_drone(0.20)
    d._hh_prev = (time.time() - 0.3, 0.10)               # climbing 0.33 m/s towards the target
    d._height_hold()
    assert not d.sent


def test_no_settle_wait_from_a_launch_pad():
    d = settling_drone(slide_s=30, slide_m=3.0)           # would never settle...
    d.range_ground = 0.09                                 # ...but the rangefinder was valid on the pad
    assert d._wait_ekf_height_settled(lambda: None) == 0.0


def test_rotate_steps_the_target_heading_and_keeps_it():
    d = Drone.__new__(Drone)
    d.x = d.y = 0.0; d.z, d.yaw, d.log = -0.3, 0.0, (lambda *a: None)
    d._tgt, sent = (0.1, 0.0, -0.3, 0.0), []
    def goto(x, y, z, yaw):
        sent.append(yaw); d._tgt = (x, y, z, yaw); d.yaw = yaw          # the drone follows instantly here
    d._goto = goto
    d._wait = lambda cond, timeout, what: None
    r = d.rotate(90)
    assert len(sent) == 6 and sent[-1] == pytest.approx(math.radians(90))
    assert all(b > a for a, b in zip(sent, sent[1:]))                    # one way, in steps
    assert d._tgt[:3] == (0.1, 0.0, -0.3)                                 # position and height kept
    assert r["net_heading_change_deg"] == pytest.approx(90.0)


def test_move_after_a_turn_uses_the_commanded_heading():
    d = Drone.__new__(Drone)
    d.x = d.y = 0.0; d.z, d.yaw, d.target_height = -0.3, math.radians(72), None
    d._tgt, sent = (0.0, 0.0, -0.3, math.radians(90)), []
    d._goto = lambda x, y, z, yaw: (sent.append((x, y, yaw)), setattr(d, "_tgt", (x, y, z, yaw)))
    d._wait = lambda cond, timeout, what: None
    d._dist = lambda *a: 0.0
    d._update = lambda *a: None
    d.move("forward", 0.2)
    x, y, yaw = sent[0]
    assert x == pytest.approx(0.0, abs=1e-9) and y == pytest.approx(0.2) and yaw == pytest.approx(math.radians(90))


def test_height_hold_backs_off_when_already_heading_to_the_target():
    d = hh_drone(0.38)                                    # too high...
    d._hh_prev = (time.time() - 0.3, 0.41)                # ...but already sinking 0.1 m/s towards 0.3 m
    d._height_hold()
    assert not d.sent or d.sent[0] < -0.03 + vehicle.HEIGHT_HOLD_GAIN * (0.38 - 0.3)   # less (or no) push down


def test_airborne_guard_keeps_checking_while_waiting():
    """Between voice commands the drone hovers while the program waits for input: the safety checks must run."""
    d = Drone.__new__(Drone)
    d.log, d.armed, calls = (lambda *a: None), True, []
    d._update = lambda duration=0.1: time.sleep(0.01)
    d._height_hold = lambda: None
    def check():
        calls.append(1)
        if len(calls) == 5:
            raise RuntimeError("0.56 m: at the 0.6 m height ceiling - landed")
    d._check_upright = check
    with pytest.raises(RuntimeError, match="ceiling"):
        with d.airborne_guard():
            time.sleep(0.3)                              # "waiting for the next command"
    assert len(calls) == 5


def test_airborne_guard_does_nothing_on_the_ground():
    d = Drone.__new__(Drone)
    d.armed = False
    d._update = lambda *a: (_ for _ in ()).throw(AssertionError("must not poll on the ground"))
    with d.airborne_guard():
        pass


def test_airborne_guard_ends_the_wait_at_once_on_a_failure():
    """2026-12-01: the motors were cut while the voice prompt waited for Enter; nothing read the telemetry for 37 s.
    The failure must end the wait straight away and be reported as itself, not as a Ctrl+C."""
    d = Drone.__new__(Drone)
    d.log, d.armed = (lambda *a: None), True
    d._update = lambda duration=0.1: time.sleep(0.01)
    d._height_hold = lambda: None
    def check():
        raise RuntimeError("0.87 m during the ceiling landing - motors stopped")
    d._check_upright = check
    t0 = time.time()
    with pytest.raises(RuntimeError, match="motors stopped"):
        with d.airborne_guard(interrupt_main=True):
            time.sleep(5)                                # "waiting for the next command" (would be input())
    assert time.time() - t0 < 2


def test_flip_check_sees_a_short_tilt_between_checks():
    """2026-12-01 (loose battery): pitch hit 58 deg for ~0.15 s between two 0.2 s checks and was missed."""
    d = Drone.__new__(Drone)
    d.armed, d.kills = True, []
    d.roll, d.pitch = 0.0, 0.3                           # latest sample: 17 deg...
    d.peak_tilt = 58.0                                   # ...but it went past 58 deg since the last check
    d.kill = lambda: d.kills.append(1)
    d.max_height_m = None
    with pytest.raises(RuntimeError, match="tilted 58"):
        d._check_upright()
    assert d.kills


def test_flip_check_peak_resets_after_each_check():
    d = Drone.__new__(Drone)
    d.armed, d.kills = True, []
    d.roll, d.pitch, d.peak_tilt = 0.05, 0.0, 20.0
    d.kill = lambda: d.kills.append(1)
    d.max_height_m = None
    d._check_upright()
    assert d.peak_tilt < 5 and not d.kills


def test_level_move_allowed_while_hovering_slightly_low():
    """2026-12-01, commands one at a time: hovering at 0.28-0.29 m, 'move forward 0.2' and 'move back 0.2' were refused
    as "would descend to 0.28 m"."""
    from nlp_drone.parser import parse
    from nlp_drone.validator import validate, State
    for text in ("move forward 0.2 metres", "move back 0.2 metres", "turn right 90 degrees"):
        ok, why = validate(parse(text).commands, State(airborne=True, altitude_m=0.28), max_altitude=0.6)
        assert ok, why
    ok, why = validate(parse("move down 0.2 metres").commands, State(airborne=True, altitude_m=0.3), max_altitude=0.6)
    assert not ok and "descend" in why[0]
    ok, why = validate(parse("move up 0.4 metres").commands, State(airborne=True, altitude_m=0.3), max_altitude=0.6)
    assert not ok and "climb" in why[0]


def _swing_drone(pairs):
    import collections
    d = Drone.__new__(Drone)
    now = time.time()
    d._motor_hist = collections.deque((now - 1 + i * 0.01, *pairs[i % len(pairs)]) for i in range(100))
    return d


def test_motor_swing_flags_the_wobble_before_the_flip():
    """2026-12-02: outputs alternating like this (right pair vs left pair) - 435 us sd - before the front-right lost lift."""
    d = _swing_drone([(1285, 1100, 1650, 1644), (1548, 1588, 1211, 1428)])
    with pytest.raises(RuntimeError, match="loose or flexing"):
        d._check_motor_swing(time.time() - 2)


def test_motor_swing_passes_a_healthy_hover():
    d = _swing_drone([(1414, 1418, 1414, 1420), (1421, 1418, 1417, 1423), (1405, 1430, 1420, 1412)])
    d._check_motor_swing(time.time() - 2)
    assert d._motor_swing_us(time.time() - 2) < 40
