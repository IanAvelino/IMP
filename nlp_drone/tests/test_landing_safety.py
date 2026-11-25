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
    d.armed, d.mode, d.last_text = True, "GUIDED", ""
    d.roll = d.pitch = 0.0
    d.range_m, d.range_t, d.range_ground = height_m, time.time(), 0.0
    d.target_height, d.kills = 0.3, []

    def update(duration=0.1):
        time.sleep(min(duration, 0.02))
        d.range_t = time.time()                   # the rangefinder keeps reporting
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
