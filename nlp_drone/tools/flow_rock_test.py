"""Optical-flow scale check by hand (props OFF): hold the drone ~30 cm above a textured floor and rock it.

  python tools/flow_rock_test.py roll     # tilt left-right for 15 s, keeping the sensor over the same spot
  python tools/flow_rock_test.py pitch    # tilt nose up-down for 15 s

Pure rotation over a fixed floor makes the floor appear to move under the sensor. ArduPilot cancels that with the
gyro (flow rate minus body rate), which only works if the sensor's flow rate equals the gyro rate during rotation.
This compares OPTICAL_FLOW.flow_rate_x/y with the body rate ArduPilot subtracts from it (ArduPilot sends
flow_comp_m = flow rate - body rate, so body rate = flow_rate - flow_comp_m, sample for sample) and suggests
FLOW_FXSCALER / FLOW_FYSCALER.
(2026-11-25: in a tethered hover the drone leaned ever further forward and pulled on the back line, as if a
forward tilt read as drifting backwards.) Read-only: it never arms or changes a parameter.
"""
import math
import socket
import sys
import time

from pymavlink import mavutil

ML = mavutil.mavlink
CONNECTION = "tcp:192.168.2.1:5760"
SECONDS = 15
MIN_RATE = 0.3          # rad/s: only use samples where the drone is clearly rotating


def connect():
    host, port = CONNECTION[4:].rsplit(":", 1)
    try:
        socket.create_connection((host, int(port)), timeout=3).close()
    except OSError:
        raise SystemExit("FAIL: cannot reach the drone - battery in and Mac on the DroneBridge WiFi?")
    m = mavutil.mavlink_connection(CONNECTION, source_system=255, source_component=193)
    t0 = time.time()
    while time.time() - t0 < 10:
        hb = m.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
        if hb and hb.autopilot != ML.MAV_AUTOPILOT_INVALID:
            m.target_system, m.target_component = hb.get_srcSystem(), hb.get_srcComponent()
            if hb.base_mode & ML.MAV_MODE_FLAG_SAFETY_ARMED:
                raise SystemExit("the drone is ARMED - disarm it and take the props off first")
            return m
    raise SystemExit("FAIL: no heartbeat from the flight controller")


def param(m, name):
    for _ in range(4):
        m.mav.param_request_read_send(m.target_system, m.target_component, name.encode(), -1)
        end = time.time() + 1.5
        while time.time() < end:
            p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
            if p and p.param_id == name:
                return p.param_value
    return None


def fit(flow, gyro, lag):
    """Least-squares flow = k * gyro using gyro samples shifted by `lag` samples; returns (k, correlation, n)."""
    pairs = [(f, gyro[i - lag]) for i, f in enumerate(flow) if 0 <= i - lag < len(gyro) and abs(gyro[i - lag]) > MIN_RATE]
    if len(pairs) < 20:
        return None, 0.0, len(pairs)
    sfg = sum(f * g for f, g in pairs); sgg = sum(g * g for _, g in pairs); sff = sum(f * f for f, _ in pairs)
    return sfg / sgg, sfg / math.sqrt(sgg * sff) if sff else 0.0, len(pairs)


def main():
    axis = sys.argv[1] if len(sys.argv) > 1 else "roll"
    if axis not in ("roll", "pitch"):
        raise SystemExit("usage: flow_rock_test.py roll|pitch")
    m = connect()
    scaler_name = "FLOW_FXSCALER" if axis == "roll" else "FLOW_FYSCALER"
    old = param(m, scaler_name) or 0.0
    for msg_id in (ML.MAVLINK_MSG_ID_OPTICAL_FLOW, ML.MAVLINK_MSG_ID_ATTITUDE, ML.MAVLINK_MSG_ID_DISTANCE_SENSOR):
        m.mav.command_long_send(m.target_system, m.target_component, ML.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                msg_id, 20_000, 0, 0, 0, 0, 0)                          # 50 Hz
    print(f"{scaler_name} is {old:g}. Hold the drone ~30 cm above the floor, props OFF.")
    print(f"Rock it {'left-right (roll)' if axis == 'roll' else 'nose up-down (pitch)'} about 15-20 deg each way, "
          f"about once a second, keeping the sensor over the same spot. Starting in 8 s - pick it up now ...")
    time.sleep(8)
    print(f"GO - rocking for {SECONDS} s")
    flow, gyro, rng, quality = [], [], [], []
    end = time.time() + SECONDS
    while time.time() < end:
        msg = m.recv_match(type=["OPTICAL_FLOW", "ATTITUDE", "DISTANCE_SENSOR"], blocking=True, timeout=1)
        if msg is None:
            continue
        t = msg.get_type()
        if t == "OPTICAL_FLOW":
            if axis == "roll":
                flow.append(msg.flow_rate_x); gyro.append(msg.flow_rate_x - msg.flow_comp_m_x)
            else:
                flow.append(msg.flow_rate_y); gyro.append(msg.flow_rate_y - msg.flow_comp_m_y)
            quality.append(msg.quality)
        elif t == "DISTANCE_SENSOR":
            rng.append(msg.current_distance / 100)
    print("stop.")
    m.close()
    if len(flow) < 100:
        raise SystemExit(f"only {len(flow)} flow samples - is the flow sensor reporting?")
    best = max(((lag,) + fit(flow, gyro, lag) for lag in range(0, 6)), key=lambda r: abs(r[2]))
    lag, k, corr, n = best
    print(f"\n{len(flow)} samples at ~{len(flow) / SECONDS:.0f} Hz; rangefinder {min(rng):.2f}-{max(rng):.2f} m; "
          f"flow quality median {sorted(quality)[len(quality) // 2]}")
    if k is None:
        raise SystemExit(f"not enough rotation (only {n} samples above {MIN_RATE} rad/s) - rock it harder")
    print(f"flow rate = {k:+.2f} x gyro rate   (correlation {corr:+.2f}, {n} samples, flow lags gyro by ~{lag * 20} ms)")
    if abs(corr) < 0.6:
        print("WEAK correlation: the flow is not tracking the rotation (texture, light, height or rocking too fast?) - repeat")
    elif k < 0:
        print(f"REVERSED: on the {axis} axis the flow turns the opposite way to the gyro - the orientation is wrong")
    else:
        new = ((1 + old / 1000) / k - 1) * 1000
        state = "OK (within 10 %)" if abs(k - 1) < 0.1 else f"suggest {scaler_name} = {new:.0f} (now {old:g})"
        print(f"{state}")


if __name__ == "__main__":
    main()
