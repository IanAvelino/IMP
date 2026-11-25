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


def test_drift_damping_is_limited_and_off_near_the_floor():
    from nlp_drone.vehicle import DRIFT_DAMP_MAX_DEG
    roll, pitch = damped(-3.0, 3.0)                # fast drift: capped
    assert abs(pitch) <= DRIFT_DAMP_MAX_DEG + 1e-6 and abs(roll) <= DRIFT_DAMP_MAX_DEG + 1e-6
    roll, pitch = damped(0.5, 0.5, height=0.01)    # sensor too close to the floor: level
    assert abs(roll) < 1e-6 and abs(pitch) < 1e-6
