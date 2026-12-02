"""PROPS OFF motor test: spins each motor on its own, in turn, so a weak or stuttering one can be heard and felt.

2026-12-02: twice the front-right corner dropped while its motor was commanded to full power (once mid-turn, once
straight off the pad), after the motor outputs had been swinging harder every flight since 2026-12-01 12:18. This
checks each motor/ESC channel without props: listen for rough, grinding or stuttering sound, a motor that starts late
or stops and restarts, or one that sounds different from the other three. Feel the motor bell (lightly) for vibration.

    python tools/motor_test.py                  # all four, 12 % for 3 s each
    python tools/motor_test.py --motor B --percent 25
"""
import argparse
import time

from pymavlink import mavutil

ML = mavutil.mavlink
# ArduPilot's motor-test letters for a quad X, in its "sequence" order: clockwise from the front-right
LETTERS = {"A": "front-right", "B": "rear-right", "C": "rear-left", "D": "front-left"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--connect", default="tcp:192.168.2.1:5760")
    ap.add_argument("--motor", choices=list(LETTERS), help="only this motor (default: all four in turn)")
    ap.add_argument("--percent", type=float, default=12.0, help="throttle %% (props off; max 30)")
    ap.add_argument("--seconds", type=float, default=3.0)
    a = ap.parse_args()
    if not 0 < a.percent <= 30:
        raise SystemExit("--percent must be 0-30 (props off)")
    if input("PROPS OFF? Type 'props off' to continue: ").strip().lower() != "props off":
        raise SystemExit("cancelled")
    m = mavutil.mavlink_connection(a.connect)
    m.wait_heartbeat(timeout=10)
    hb = m.recv_match(type="HEARTBEAT", blocking=True, timeout=5)
    if hb and hb.base_mode & ML.MAV_MODE_FLAG_SAFETY_ARMED:
        raise SystemExit("the drone is armed - disarm it first")
    for letter in ([a.motor] if a.motor else list(LETTERS)):
        n = "ABCD".index(letter) + 1
        input(f"\nmotor {letter} ({LETTERS[letter]}): [Enter] to spin it at {a.percent:g} % for {a.seconds:g} s ")
        m.mav.command_long_send(m.target_system, m.target_component, ML.MAV_CMD_DO_MOTOR_TEST, 0,
                                n, ML.MOTOR_TEST_THROTTLE_PERCENT, a.percent, a.seconds, 1,
                                ML.MOTOR_TEST_ORDER_SEQUENCE, 0)
        ack = m.recv_match(type="COMMAND_ACK", blocking=True, timeout=3)
        if ack is None or ack.result != ML.MAV_RESULT_ACCEPTED:
            print(f"  refused ({getattr(ack, 'result', 'no reply')}); last message:",
                  getattr(m.recv_match(type="STATUSTEXT", blocking=True, timeout=1), "text", "-"))
            continue
        end = time.time() + a.seconds + 0.5
        while time.time() < end:
            msg = m.recv_match(type=["SERVO_OUTPUT_RAW", "STATUSTEXT"], blocking=True, timeout=0.5)
            if msg is not None and msg.get_type() == "STATUSTEXT":
                print("  FC:", msg.text)
        print(f"  {LETTERS[letter]} done - did it start at once, run smoothly and sound like the others?")


if __name__ == "__main__":
    main()
