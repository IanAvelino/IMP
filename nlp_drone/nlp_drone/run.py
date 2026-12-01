"""Voice or text -> commands -> safety check -> drone (simulated or real).

  python -m nlp_drone.run --sitl --text "take off then move forward one metre then land"
  python -m nlp_drone.run --sitl --mic                  # push-to-talk loop, Whisper by default
  python -m nlp_drone.run --sitl --mic --viewer         # ...and watch it in the live 3D viewer
  python -m nlp_drone.run --wav clip.wav --dry-run      # transcribe + parse + check only
  python -m nlp_drone.run --connect udp:<bridge-ip>:<port> --mic   # real drone via the ESP32 bridge (check DroneBridge settings)
"""
import argparse
import contextlib
import signal
import time
from pathlib import Path

from . import sim, stt
from .vehicle import CEILING_KILL_MARGIN_M, CEILING_LAND_BELOW_M
from .parser import parse
from .validator import validate, State, MAX_ALTITUDE_M

FLIGHTS = Path(__file__).resolve().parent.parent / "flights"     # telemetry logs of real flights
REAL_MAX_HEIGHT_M = 0.6        # tethered (single line) indoor tests: lands from 0.55 m, motors stop above 0.75 m
                               # (was 0.5: the lift-off overshoot to 0.4-0.47 m kept tripping the 0.45 m landing,
                               # 2026-11-29; it settles back to the target within ~3 s)


class EmergencyStop(BaseException):
    """Raised by Ctrl+\\ after the motors are stopped. A BaseException so that nothing on the way out
    (such as handle()'s Ctrl+C 'hold position' path) treats it as a normal interruption."""


def handle(text, drone, log=print):
    """Parse, check and (unless drone is None) fly one utterance. Returns a list of step results."""
    r = parse(text)
    log(f"  heard   : {text!r}")
    log(f"  parsed  : {[str(c) for c in r.commands] or '-'}")
    if r.errors:
        log(f"  REJECTED: {'; '.join(r.errors)}")
        return None
    ceiling = getattr(drone, "max_height_m", None) or MAX_ALTITUDE_M
    ok, why = validate(r.commands, drone.state() if drone else State(), max_altitude=ceiling)
    if not ok:
        log(f"  REJECTED: {'; '.join(why)}")
        return None
    if drone is None:
        log("  (dry run - nothing sent)")
        return []
    results = []
    try:
        for c in r.commands:
            t0 = time.time()
            res = drone.execute(c)
            results.append((str(c), res, round(time.time() - t0, 1)))
            log(f"  done    : {c}  {res}  [{results[-1][2]} s]")
    except KeyboardInterrupt:
        drone.hold()
        log("  INTERRUPTED: holding position; remaining steps cancelled")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--wav", help="audio file to transcribe")
    src.add_argument("--mic", action="store_true", help="push-to-talk from the microphone")
    ap.add_argument("--engine", default="whisper:base.en", help="whisper:base.en | whisper:tiny.en | vosk | vosk:free")
    ap.add_argument("--sitl", action="store_true", help="start a local ArduPilot simulator and fly it")
    ap.add_argument("--speedup", type=int, default=1, help="SITL speed multiplier")
    ap.add_argument("--connect", default=None, help="MAVLink connection string for a real/remote vehicle")
    ap.add_argument("--dry-run", action="store_true", help="do not connect to any vehicle")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt on a real vehicle")
    ap.add_argument("--max-height", type=float, default=None,
                    help="height ceiling in metres, from the rangefinder (default 0.5 on a real drone, none in SITL)")
    ap.add_argument("--viewer", action="store_true", help="open the live 3D viewer in your browser")
    ap.add_argument("--viewer-connect", default=None,
                    help="second MAVLink link for the viewer (default with --sitl: tcp:127.0.0.1:5762)")
    args = ap.parse_args()

    model = stt.make(args.engine) if (args.wav or args.mic) else None
    proc, drone = None, None
    try:
        if not args.dry_run:
            from .vehicle import Drone
            conn = args.connect
            if args.sitl:
                proc, conn, log = sim.start(args.speedup)
                print(f"SITL started (log: {log})")
            max_height = args.max_height if args.max_height is not None else (None if args.sitl else REAL_MAX_HEIGHT_M)
            # real drone: always the slow take-off. 2026-11-28 the MTF-01 gave a flow position on the floor (2 cm),
            # so the automatic choice took ArduPilot's fast barometer take-off and overshot to 0.54 m
            drone = Drone(conn or sim.CONNECTION, max_height_m=max_height, slow_takeoff=True if not args.sitl else None)
            print(f"connected: mode {drone.mode}, armed {drone.armed}")
            if not args.sitl:
                # the FC has no SD card, so record the flight here: everything received, as a .tlog
                # (opens in Mission Planner / MAVExplorer)
                FLIGHTS.mkdir(exist_ok=True)
                tlog = FLIGHTS / time.strftime("%Y%m%d-%H%M%S.tlog")
                drone.m.logfile = open(tlog, "wb", buffering=0)        # unbuffered: nothing lost if we stop abruptly
                print(f"telemetry log: {tlog}")
        viewer = None
        if args.viewer:
            vconn = args.viewer_connect or ("tcp:127.0.0.1:5762" if args.sitl else None)
            if vconn is None:
                print("viewer: pass --viewer-connect <second MAVLink link> for a non-simulated vehicle")
            else:
                from .viewer import Viewer
                viewer = Viewer(vconn)
                print(f"3D viewer: {viewer.start()}")
        real = drone is not None and not args.sitl
        if drone is not None:
            # Emergency stop on the program's own link (a second WiFi connection proved unreliable):
            # Ctrl+\ force-disarms at once. Ctrl+C still means "hold, then the failsafe lands it".
            def emergency_stop(signum, frame):
                drone.kill()
                print("\n  EMERGENCY STOP: motors disarmed")
                raise EmergencyStop()                  # abandon whatever step was running - nothing continues
            signal.signal(signal.SIGQUIT, emergency_stop)
            print("  Ctrl+C = hold position and land | Ctrl+\\ = EMERGENCY motor stop")
            if drone.max_height_m:
                print(f"  height ceiling {drone.max_height_m:g} m: commands above it are refused, from "
                      f"{drone.max_height_m - CEILING_LAND_BELOW_M:g} m it lands, "
                      f"above {drone.max_height_m + CEILING_KILL_MARGIN_M:g} m the motors stop")

        def log(msg):
            print(msg)
            if viewer:
                viewer.publish(msg)

        def confirmed(text):
            # only the take-off is confirmed: once the drone is in the air, a spoken command is flown straight away
            # (it still has to parse cleanly and pass the validator; Ctrl+C at the prompt lands)
            if real and not args.yes and not (drone is not None and drone.armed):
                r = parse(text)
                if input(f"  send {[str(c) for c in r.commands]} to the REAL drone? [y/N] ").lower() != "y":
                    print("  cancelled"); return False
            return True

        def one(text):
            if confirmed(text):
                handle(text, drone, log=log)

        if args.text:
            one(args.text)
        elif args.wav:
            text, dt = stt.timed(model, args.wav)
            print(f"  ({model.name}: {dt:.2f} s)")
            one(text)
        else:
            print("Push-to-talk. Ctrl+C at the prompt to quit.")
            while True:
                # between commands the drone may be hovering: keep its safety checks and height hold running
                # while we wait for the next one (2026-11-29: commands given one at a time)
                with (drone.airborne_guard(interrupt_main=True) if drone is not None else contextlib.nullcontext()):
                    if drone is not None and drone.armed:
                        print("  (hovering - waiting for the next command; Ctrl+C here lands)")
                    audio = stt.record_push_to_talk()
                    text, dt = stt.timed(model, audio)
                    print(f"  ({model.name}: {dt:.2f} s)")
                    ok = confirmed(text)
                if ok:
                    handle(text, drone, log=log)
    except EmergencyStop:
        print("  program stopped after the emergency stop - check the drone before flying again")
    except KeyboardInterrupt:
        print("\nbye")
    except Exception as e:                               # report it, then make sure the drone is safe below
        print(f"  ERROR: {type(e).__name__}: {e}")
    finally:
        if drone is not None:                            # never exit leaving the drone armed
            try:
                state = drone.safe_stop()
                if state != "disarmed":
                    print(f"  safety on exit: {state}")
            except BaseException as e:
                print(f"  WARNING: could not confirm the drone is disarmed ({e}) - press Ctrl+\\ or unplug the battery")
        if proc:
            sim.stop(proc)


if __name__ == "__main__":
    main()
