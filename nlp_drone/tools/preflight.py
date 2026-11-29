"""Pre-flight check of the real drone over the WiFi link, with the props OFF and the drone sitting still.

  python tools/preflight.py                      # DroneBridge access point (192.168.2.1, TCP 5760)
  python tools/preflight.py tcp:<esp32-ip>:5760

Read-only: requests telemetry and reads parameters, never arms or changes anything. Checks:
  battery voltage, the tuning/safety parameters, gyro rates and yaw drift while still (a bad gyro
  calibration at power-up shows as a non-zero rate / drifting yaw), rangefinder, optical flow, EKF.
"""
import math
import socket
import statistics
import sys
import time

from pymavlink import mavutil

ML = mavutil.mavlink
CONNECTION = sys.argv[1] if len(sys.argv) > 1 else "tcp:192.168.2.1:5760"
MIN_ARM_V = 11.4            # the FC refuses to arm below about this
GOOD_V = 12.2
GYRO_LIMIT_DPS = 1.0        # mean rate while still; bigger = gyro offsets wrong (moved during power-up)
YAW_DRIFT_LIMIT_DPM = 5.0   # deg per minute of yaw drift while still (no compass: yaw is pure gyro)
SAMPLE_S = 10
VZ_LIMIT_MS = 0.05          # EKF vertical speed while still: more = the EKF has no usable height on the ground
STALE_FLOOR_HEIGHT_M = 0.15  # EKF height on the floor further from 0 = left over from an earlier flight (vehicle.py)

# value expected on the FC (tuning rounds 1-2 + safety settings), with a tolerance
EXPECTED = {
    "INS_GYRO_FILTER": 80, "ATC_ANGLE_MAX": 15, "MOT_SPIN_MIN": 0.10, "MOT_SPIN_ARM": 0.08, "MOT_PWM_TYPE": 5,
    "ATC_RAT_RLL_P": 0.09, "ATC_RAT_RLL_I": 0.09, "ATC_RAT_RLL_D": 0.0027,
    "ATC_RAT_PIT_P": 0.07, "ATC_RAT_PIT_I": 0.07, "ATC_RAT_PIT_D": 0.0015,
    "MOT_THST_HOVER": None,            # just report it
    "FS_EKF_THRESH": 0.8, "FS_GCS_ENABLE": 5, "FENCE_ENABLE": 1, "FENCE_ALT_MAX": 1.5,
    "EK3_SRC1_POSZ": 1, "EK3_SRC1_VELXY": 5, "RNGFND1_MIN": 0.01, "EK3_SRC2_POSXY": 0, "EK3_SRC2_VELXY": 5, "EK3_SRC2_POSZ": 2, "EK3_SRC2_VELZ": 0, "EK3_SRC2_YAW": 0, "EK3_RNG_USE_HGT": 70, "EK3_RNG_M_NSE": 0.1, "GUID_OPTIONS": 0, "WP_SPD_UP": 0.5, "WP_SPD_DN": 0.5, "FLOW_ORIENT_YAW": -9000,
}


def connect():
    if CONNECTION.startswith("tcp:"):              # pymavlink keeps retrying a dead TCP address: check first
        host, port = CONNECTION[4:].rsplit(":", 1)
        try:
            socket.create_connection((host, int(port)), timeout=3).close()
        except OSError:
            raise SystemExit(f"FAIL: cannot reach {host}:{port} - is the Mac on the DroneBridge WiFi and the battery in?")
    m = mavutil.mavlink_connection(CONNECTION, source_system=255, source_component=191)
    t0 = time.time()
    while time.time() - t0 < 10:
        hb = m.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
        if hb and hb.autopilot != ML.MAV_AUTOPILOT_INVALID and hb.get_srcSystem() != 0:
            m.target_system, m.target_component = hb.get_srcSystem(), hb.get_srcComponent()
            return m, hb
    raise SystemExit("FAIL: no heartbeat from the flight controller (on the DroneBridge WiFi? battery in?)")


def param(m, name):
    for _ in range(4):
        m.mav.param_request_read_send(m.target_system, m.target_component, name.encode(), -1)
        end = time.time() + 1.5
        while time.time() < end:
            p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
            if p and p.param_id == name:
                return p.param_value
    return None


def stream(m, msg_id, hz):
    m.mav.command_long_send(m.target_system, m.target_component, ML.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                            msg_id, int(1e6 / hz), 0, 0, 0, 0, 0)


def main():
    print(f"connecting to {CONNECTION} ...")
    m, hb = connect()
    armed = bool(hb.base_mode & ML.MAV_MODE_FLAG_SAFETY_ARMED)
    print(f"OK   flight controller: mode {mavutil.mode_string_v10(hb)}, {'ARMED - stop!' if armed else 'disarmed'}")
    problems = []

    print("\nparameters")
    for name, want in EXPECTED.items():
        v = param(m, name)
        if v is None:
            print(f"  ??   {name:16s} no reply"); problems.append(f"{name} unread"); continue
        if want is None:
            print(f"  --   {name:16s} {v:g}"); continue
        ok = math.isclose(v, want, rel_tol=0.02, abs_tol=1e-4)
        print(f"  {'OK ' if ok else 'BAD'}  {name:16s} {v:g}" + ("" if ok else f"   (expected {want:g})"))
        if not ok:
            problems.append(f"{name} = {v:g}, expected {want:g}")

    for msg_id, hz in ((ML.MAVLINK_MSG_ID_ATTITUDE, 20), (ML.MAVLINK_MSG_ID_SYS_STATUS, 2),
                       (ML.MAVLINK_MSG_ID_DISTANCE_SENSOR, 10), (ML.MAVLINK_MSG_ID_OPTICAL_FLOW, 10),
                       (ML.MAVLINK_MSG_ID_EKF_STATUS_REPORT, 2), (ML.MAVLINK_MSG_ID_LOCAL_POSITION_NED, 10)):
        stream(m, msg_id, hz)
    print(f"\nsampling for {SAMPLE_S} s - keep the drone completely still ...")
    rates, yaws, volts, rng, flowq, ekf, vert = [], [], [], [], [], None, []
    t0 = time.time()
    while time.time() - t0 < SAMPLE_S:
        msg = m.recv_match(type=["ATTITUDE", "SYS_STATUS", "DISTANCE_SENSOR", "OPTICAL_FLOW", "EKF_STATUS_REPORT",
                                 "LOCAL_POSITION_NED"],
                           blocking=True, timeout=1)
        if msg is None:
            continue
        t = msg.get_type()
        if t == "ATTITUDE":
            rates.append((math.degrees(msg.rollspeed), math.degrees(msg.pitchspeed), math.degrees(msg.yawspeed)))
            yaws.append((time.time(), math.degrees(msg.yaw), math.degrees(msg.roll), math.degrees(msg.pitch)))
        elif t == "SYS_STATUS" and msg.voltage_battery > 0:
            volts.append(msg.voltage_battery / 1000)
        elif t == "DISTANCE_SENSOR":
            rng.append(msg.current_distance)
        elif t == "OPTICAL_FLOW":
            flowq.append(msg.quality)
        elif t == "EKF_STATUS_REPORT":
            ekf = msg
        elif t == "LOCAL_POSITION_NED":
            vert.append((msg.z, msg.vz))

    print("\nbattery")
    if volts:
        v = statistics.median(volts)
        state = "OK " if v >= GOOD_V else ("LOW" if v >= MIN_ARM_V else "BAD")
        print(f"  {state}  {v:.2f} V" + ("" if v >= GOOD_V else "   (charge it: <11.4 V will not arm, aim for ~12.5 V)"))
        if v < GOOD_V:
            problems.append(f"battery {v:.2f} V")
    else:
        print("  ??   no voltage received"); problems.append("no battery voltage")

    print("\ngyro (still)")
    if len(rates) > 20:
        for i, axis in enumerate(("roll", "pitch", "yaw")):
            mean = statistics.mean(r[i] for r in rates)
            ok = abs(mean) < GYRO_LIMIT_DPS
            print(f"  {'OK ' if ok else 'BAD'}  {axis:5s} rate {mean:+.2f} deg/s")
            if not ok:
                problems.append(f"{axis} gyro {mean:+.2f} deg/s while still")
        (ta, ya, ra, pa), (tb, yb, _, _) = yaws[0], yaws[-1]
        drift = ((yb - ya + 180) % 360 - 180) / ((tb - ta) / 60)
        ok = abs(drift) < YAW_DRIFT_LIMIT_DPM
        print(f"  {'OK ' if ok else 'BAD'}  yaw drift {drift:+.1f} deg/min")
        print(f"  --   level: roll {ra:+.1f}, pitch {pa:+.1f} deg (floor not perfectly flat is fine within ~2 deg)")
        if not ok:
            problems.append(f"yaw drift {drift:+.1f} deg/min")
        if not (abs(ra) < 3 and abs(pa) < 3):
            problems.append(f"not level: roll {ra:+.1f}, pitch {pa:+.1f}")
    else:
        print("  ??   too few ATTITUDE messages"); problems.append("no attitude data")

    print("\nsensors")
    if rng:
        print(f"  OK   rangefinder {statistics.median(rng)} cm on the ground")
    else:
        print("  BAD  no rangefinder data"); problems.append("no rangefinder")
    if flowq:
        print(f"  --   optical flow quality {statistics.median(flowq)} on the ground (0 is normal: too close to focus)")
    else:
        print("  BAD  no optical-flow messages"); problems.append("no optical flow messages")
    if ekf:
        print(f"  --   EKF flags 0x{ekf.flags:04x}, velocity variance {ekf.velocity_variance:.2f}")
    if len(vert) > 20:
        vz = statistics.mean(v for _, v in vert)
        dz = vert[-1][0] - vert[0][0]
        ok = abs(vz) < VZ_LIMIT_MS and abs(dz) < 0.15      # a barometer wanders ~0.1 m indoors; the vz bias is what matters
        print(f"  {'OK ' if ok else 'BAD'}  EKF vertical speed {vz:+.3f} m/s, height estimate moved {-dz:+.2f} m while still")
        if not ok:
            problems.append(f"EKF height drifting while still ({vz:+.3f} m/s, {-dz:+.2f} m in {SAMPLE_S} s) - "
                            "(barometer still warming up, or no valid height source on the ground)")
        z = statistics.mean(v for v, _ in vert)
        ok = abs(z) < STALE_FLOOR_HEIGHT_M
        print(f"  {'OK ' if ok else 'BAD'}  EKF height on the floor {-z:+.2f} m" + ("" if ok else
              "   (left over from an earlier flight: unplug and replug the battery, wait ~1 min, run this again)"))
        if not ok:
            problems.append(f"stale EKF height {-z:+.2f} m on the floor - restart the flight controller")
    else:
        print("  ??   too few LOCAL_POSITION_NED messages"); problems.append("no EKF position data")

    print("\n" + ("PASS - ready for props on" if not problems else "NOT READY:\n  - " + "\n  - ".join(problems)))
    m.close()
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
