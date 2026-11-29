"""SITL with the real drone's settings (real_drone.parm): optical flow only, no GPS/compass/RC,
link-loss failsafe. Skipped if SITL isn't built. ~1.5 min."""
import time
import pytest
from pymavlink import mavutil

from nlp_drone import sim
from nlp_drone.run import handle

pytestmark = pytest.mark.skipif(not sim.available(), reason="ArduPilot SITL not built")


@pytest.fixture
def sitl():
    proc, conn, _ = sim.start(speedup=1, real_drone=True)
    try:
        yield conn
    finally:
        sim.stop(proc)


def test_mission_on_optical_flow_only(sitl):
    from nlp_drone.vehicle import Drone
    drone = Drone(sitl, log=lambda *a: None)
    steps = handle("take off to one metre, move forward one metre, turn right ninety degrees, "
                   "move left half a metre and land", drone, log=print)
    assert steps and len(steps) == 5
    res = {name: r for name, r, _ in steps}
    assert res["takeoff(altitude_m=1)"]["achieved_alt_m"] >= 0.9
    for name, r, _ in steps:
        if name.startswith("move"):
            assert r["final_error_m"] < 0.15, name
    assert not drone.state().airborne


def test_slow_takeoff_hands_over_to_guided(sitl):
    """The real drone has no flow position on the ground (sensor 3 mm from the floor): take off level in
    GUIDED_NOGPS, switch to GUIDED once the flow gives a position, then hold, move and land as normal."""
    from nlp_drone.vehicle import Drone, HANDOVER_MIN_ALT_M, HANDOVER_MAX_ALT_M
    drone = Drone(sitl, log=lambda *a: None, slow_takeoff=True)
    steps = handle("take off to half a metre, move forward half a metre and land", drone, log=print)
    assert steps and len(steps) == 3
    takeoff = steps[0][1]
    assert takeoff["slow_takeoff"] and HANDOVER_MIN_ALT_M <= takeoff["handover_alt_m"] < HANDOVER_MAX_ALT_M
    assert takeoff["achieved_alt_m"] >= 0.45
    assert steps[1][1]["final_error_m"] < 0.15
    assert not drone.state().airborne
    assert drone._param("FS_EKF_THRESH", None) == pytest.approx(0.8)   # EKF failsafe back on after take-off


def test_slow_takeoff_lands_if_flow_never_comes(sitl):
    """Safety branch: with no flow at all, the slow take-off must stop by HANDOVER_MAX_ALT_M and land."""
    from nlp_drone.vehicle import Drone, HANDOVER_MAX_ALT_M
    drone = Drone(sitl, log=lambda *a: None, slow_takeoff=True)
    drone.m.mav.param_set_send(drone.m.target_system, drone.m.target_component, b"SIM_FLOW_ENABLE", 0,
                               mavutil.mavlink.MAV_PARAM_TYPE_REAL32)
    drone._update(8.0)                                        # let the EKF drop its flow position
    highest = 0.0
    original_update = drone._update
    def tracking_update(duration=0.1):
        nonlocal highest
        original_update(duration)
        highest = max(highest, drone.rel_alt)
    drone._update = tracking_update
    with pytest.raises(RuntimeError, match="no optical-flow position"):
        drone.takeoff(0.5)
    assert not drone.armed
    # the lift-off itself can hop past HANDOVER_MAX_ALT_M (SITL's heavier quad hops to ~0.65 m) - what
    # matters is that it turns round and lands, well below the 1.5 m fence
    assert highest < 1.0, f"climbed to {highest:.2f} m without a position"


def test_height_ceiling_lands_the_drone(sitl):
    """max_height_m=0.5: a runaway climb is landed from 0.45 m, and the motors are stopped by 0.65 m."""
    from nlp_drone.vehicle import Drone, CEILING_KILL_MARGIN_M
    drone = Drone(sitl, log=lambda *a: None, max_height_m=0.5)
    drone.takeoff(0.3)
    highest = 0.0
    original_update = drone._update
    def tracking_update(duration=0.1):
        nonlocal highest
        original_update(duration)
        highest = max(highest, drone.height_m())
    drone._update = tracking_update
    drone._goto(drone.x, drone.y, drone.z - 0.6, drone.yaw)  # bypass the validator: climb towards 0.9 m
    with pytest.raises(RuntimeError, match="ceiling") as stopped:
        drone._wait(lambda: False, 30, "climb past the ceiling")
    print(f"\n {stopped.value} (highest {highest:.2f} m)")
    drone._update(3.0)                                       # let the disarm reach us
    assert not drone.armed
    assert highest < 0.5 + CEILING_KILL_MARGIN_M + 0.05, f"reached {highest:.2f} m with a 0.5 m ceiling"


def test_height_hold_on_rangefinder_despite_ekf_height_drift(sitl):
    """2026-11-25 on the real drone: the EKF's height settled onto the rangefinder only seconds after lift-off,
    and a hold that targeted the EKF height sank from 0.38 to 0.08 m. Reproduce an EKF height that drifts
    (barometer as the only height source, drifting 4 cm/s): the hold must still keep the rangefinder height."""
    from nlp_drone.vehicle import Drone
    drone = Drone(sitl, log=lambda *a: None)
    for name, value in (("EK3_SRC1_POSZ", 1), ("EK3_SRC2_POSZ", 1), ("EK3_RNG_USE_HGT", -1)):   # barometer only
        drone._set_param(name, value)
    drone._update(5.0)
    drone.takeoff(0.5)
    drone._set_param("SIM_BARO_DRIFT", 0.04)
    z0, heights = drone.z, []
    original_update = drone._update
    def tracking_update(duration=0.1):
        original_update(duration)
        if drone._range_fresh():
            heights.append(drone.height_m())
    drone._update = tracking_update
    drone.hold(15)
    drone._update = original_update
    drone._set_param("SIM_BARO_DRIFT", 0)
    ekf_drift = abs(drone.z - z0)
    drone.land()
    print(f"\nEKF height drifted {ekf_drift:.2f} m; rangefinder height {min(heights):.2f}-{max(heights):.2f} m")
    assert ekf_drift > 0.3, "the EKF height did not drift - the test is not exercising the height hold"
    settled = heights[20:]                                   # after ~2 s: the climb hands over to the hold first
    assert 0.4 <= min(settled) and max(settled) <= 0.6, f"held {min(settled):.2f}-{max(settled):.2f} m, not 0.5 m"
    assert min(heights) >= 0.3, f"dipped to {min(heights):.2f} m as the hold began"


def test_rangefinder_height_source_in_flight(sitl):
    """The real configuration: barometer height on the floor (source set 1), switched to the rangefinder once
    airborne (set 2). With the barometer drifting 4 cm/s in the air, the EKF itself must stay honest: its vertical
    speed near zero and its height steady, and the drone must hold the requested rangefinder height."""
    from nlp_drone.vehicle import Drone
    drone = Drone(sitl, log=print)
    drone._set_param("EK3_RNG_USE_HGT", -1)                   # only the source-set switch may bring in the rangefinder
    drone.takeoff(0.5)
    drone._set_param("SIM_BARO_DRIFT", 0.04)
    z0, heights, vzs = drone.z, [], []
    original_update = drone._update
    def tracking_update(duration=0.1):
        original_update(duration)
        if drone._range_fresh():
            heights.append(drone.height_m())
            vzs.append(-drone.climb_ms)
    drone._update = tracking_update
    drone.hold(15)
    drone._update = original_update
    drone._set_param("SIM_BARO_DRIFT", 0)
    ekf_drift = abs(drone.z - z0)
    mean_vz = sum(vzs) / len(vzs)
    drone.land()
    print(f"\nEKF height moved {ekf_drift:.2f} m, mean EKF vz {mean_vz:+.3f} m/s; "
          f"rangefinder height {min(heights):.2f}-{max(heights):.2f} m")
    assert ekf_drift < 0.15 and abs(mean_vz) < 0.05, "the EKF is still following the drifting barometer"
    settled = heights[20:]                                   # after ~2 s: the climb hands over to the hold first
    assert 0.4 <= min(settled) and max(settled) <= 0.6, f"held {min(settled):.2f}-{max(settled):.2f} m, not 0.5 m"
    assert min(heights) >= 0.3, f"dipped to {min(heights):.2f} m as the hold began"


def test_height_target_follows_an_ekf_height_reset(sitl):
    """2026-11-28 on the real drone: switching to rangefinder height made the EKF z jump 1.0 m in one step, the GUIDED
    target stayed in the old frame and the drone climbed to the ceiling. Build up a barometer error on source set 1,
    then switch to set 2 (the EKF drops the error in one step): the drone must stay at the requested height."""
    from nlp_drone.vehicle import Drone, BARO_SOURCE_SET, RANGEFINDER_SOURCE_SET
    logs = []
    drone = Drone(sitl, log=logs.append)
    drone._set_param("EK3_RNG_USE_HGT", -1)                   # only the source-set switch may bring in the rangefinder
    drone.takeoff(0.5)
    drone._use_source_set(BARO_SOURCE_SET)
    drone._set_param("SIM_BARO_DRIFT", 0.05)
    drone.hold(12)                                           # the EKF height follows the drifting barometer...
    drone._set_param("SIM_BARO_DRIFT", 0)
    z_before = drone.z
    drone._use_source_set(RANGEFINDER_SOURCE_SET)            # ...and jumps back when the rangefinder takes over
    heights = []
    original_update = drone._update
    def tracking_update(duration=0.1):
        original_update(duration)
        if drone._range_fresh():
            heights.append(drone.height_m())
    drone._update = tracking_update
    drone.hold(10)
    drone._update = original_update
    jump = drone.z - z_before
    drone.land()
    resets = [line for line in logs if "EKF position reset" in line]
    print(f"\nEKF z moved {jump:+.2f} m at the switch; {resets}; height {min(heights):.2f}-{max(heights):.2f} m")
    assert resets, "no EKF height reset (> EKF_RESET_JUMP_M) was detected at the switch"
    # without the fix the drone moves by the whole jump (0.5 m +/- ~0.3 m)
    assert 0.35 <= min(heights) and max(heights) <= 0.65, f"held {min(heights):.2f}-{max(heights):.2f} m, not 0.5 m"


def test_altitude_fence_blocks_climb_above_ceiling(sitl):
    """FENCE_ALT_MAX=1.5: with an EKF origin set, GUIDED refuses a target above the ceiling, so the drone
    stays below 1.5 m. (An uncommanded climb past it would switch to LAND - FENCE_ACTION=2.)"""
    from nlp_drone.vehicle import Drone
    drone = Drone(sitl, log=lambda *a: None)
    drone.takeoff(0.5)                                       # the fence must not stop a normal take-off
    drone._goto(drone.x, drone.y, -2.2, drone.yaw)           # bypasses the validator on purpose
    highest, end = drone.rel_alt, time.time() + 15
    while time.time() < end:
        drone._update(0.5)
        highest = max(highest, drone.rel_alt)
    assert highest < 1.5, f"climbed to {highest:.2f} m despite the 1.5 m fence"
    drone.land()


def test_link_loss_lands_the_drone(sitl):
    """FS_GCS_ENABLE=5: when the program's heartbeats stop, the drone must land and disarm by itself."""
    from nlp_drone.vehicle import Drone
    drone = Drone(sitl, log=lambda *a: None)
    drone.takeoff(1.0)
    watch = mavutil.mavlink_connection("tcp:127.0.0.1:5762", source_system=200)   # observer only
    assert watch.wait_heartbeat(timeout=10)
    drone.m.close()                                          # simulate the WiFi dropping
    t0, modes = time.time(), []
    while time.time() - t0 < 40:
        msg = watch.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
        if msg is None or msg.type == mavutil.mavlink.MAV_TYPE_GCS:
            continue
        modes.append(mavutil.mode_string_v10(msg))
        if not msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
            break
    else:
        pytest.fail(f"still armed 40 s after link loss (modes seen: {sorted(set(modes))})")
    assert "LAND" in modes
    print(f"\nlanded and disarmed {time.time() - t0:.1f} s after the link dropped")
