"""ArduCopter control over MAVLink (GUIDED mode). Works the same against SITL or the real drone.

Moves are body-relative (forward = where the nose points) and keep the current heading.
"""
import collections
import contextlib
import math
import signal
import threading
import time
from pymavlink import mavutil

from .validator import State

ML = mavutil.mavlink
POS_TOL_M = 0.10
YAW_TOL_DEG = 3.0
ROTATE_STEP_DEG = 15.0           # turns step the GUIDED target heading this much ...
ROTATE_STEP_S = 0.3              # ... this often (~50 deg/s)
CLIMB_FRACTION = 0.95
# After the slow take-off's hand-over, climb the rest of the way in steps, each re-referenced to the rangefinder
# (2026-11-29: one 0.14 -> 0.3 m GUIDED target overshot to 0.51 m - the EKF height lagged the climb - and hit the ceiling)
FINAL_CLIMB_MS = 0.1
SETTLE_S = 1.0
HEARTBEAT_S = 1.0       # ArduPilot's GCS failsafe (FS_GCS_ENABLE) fires when these stop for FS_GCS_TIMEOUT

# Slow take-off (GUIDED_NOGPS): the MTF-01's flow camera can't see the floor from its 3 mm ground
# clearance, so on the ground there is no position estimate and GUIDED refuses to arm. Instead climb
# level and slowly with no position hold, and hand over to GUIDED once the flow gives a position.
CLIMB_RATE_GAIN = 1.0       # climb-rate correction per m/s of rangefinder climb-rate error, after lift-off
BRAKE_MAX_MS = 0.3          # largest descent rate asked for when braking the climb at the hand-over
# Throttle-controlled slow take-off (GUID_OPTIONS bit 3: SET_ATTITUDE_TARGET thrust is a throttle level, not a climb-rate
# request). 2026-11-29: as a climb-rate request the lift-off surged to 0.39-0.48 m every time - ArduPilot sets the throttle
# from its own vertical speed, which under-reads a fast lift-off by half. So the program sets the throttle itself:
# ramp up on the pad until the rangefinder shows lift-off, then hold the climb rate measured by the rangefinder.
GUID_THRUST_AS_THRUST = 8
THR_START_FRAC = 0.5             # start the ramp at this fraction of MOT_THST_HOVER
THR_RAMP_PER_S = 0.12            # throttle ramp on the pad, per second
THR_MAX_FRAC = 1.5               # never more than this x MOT_THST_HOVER
THR_LIFT_BACKOFF = 0.05          # once off the pad, start from the lift-off throttle less this fraction
THR_MIN_FRAC = 0.5               # never less than this x the lift-off throttle while climbing
THR_KP = 0.15                    # throttle per m/s of climb-rate error (rangefinder)
THR_KI = 0.05                    # throttle per m of accumulated climb-rate error
THR_I_MAX = 0.05
THR_STUCK_S = 2.0                # at full ramp this long without lifting -> abort
SLOW_CLIMB_MS = 0.15        # climb rate before the hand-over (0.25 actually climbed 0.36 m/s and carried on to 0.44 m
                            # during the hand-over wait, 2026-11-29)
HANDOVER_MIN_ALT_M = 0.06   # don't trust a flow position below this (was 0.12; on the launch pad the sensor is
                            # already 9-14 cm up and has a flow position, and the rate-only climb before the
                            # hand-over surged to 0.45 m - the EKF under-reads a fast lift-off, 2026-11-29)
HANDOVER_MAX_ALT_M = 0.40   # still no position by here -> land
FLIP_LIMIT_DEG = 35.0       # tilt beyond this at any point while armed -> stop the motors (checked against the largest
                            # tilt since the last check: 2026-12-01 a loose battery pitched it to 58 deg for ~0.15 s
                            # between two 0.2 s checks and it went unnoticed)
# Motor-output wobble during the take-off: standard deviation of (right - left) and (front - back) motor outputs over
# each 2 s of the climb. Healthy flights 25-140 us; 2026-12-01 12:18 reached 516 us in the climb, and the next flight
# (2026-12-02) sat at 440-500 us (motors slammed to minimum 12 % of the time), lost the front-right motor's lift
# mid-turn and flipped.
MOTOR_SWING_MAX_US = 250
MOTOR_SWING_FROM_S = 3.0          # skip the spool-up and lift-off from the pad
TAKEOFF_MAX_DRIFT_M = 0.5   # a pad take-off that ends further than this from the pad went wrong -> land, don't hover
                            # (2026-12-01: the loose-battery take-off ended 1.15 m away and still reported 'done')
SLOW_TAKEOFF_TIMEOUT_S = 20
HANDOVER_RETRY_S = 5        # keep asking for GUIDED this long at the hand-over height, then land
# ArduPilot raises its EKF failsafe ~1 s after arming without a position, and then refuses GUIDED until the
# position has been good for a further second. The slow take-off disables it (FS_EKF_THRESH 0) until GUIDED
# has taken over, then restores this value; connecting also restores it if a run was cut short.
FS_EKF_THRESH_NORMAL = 0.8
# Height ceiling (rangefinder): LAND once within CEILING_LAND_BELOW_M of it; stop the motors once
# CEILING_KILL_MARGIN_M above it. LAND brakes smoothly, so a climbing drone carries on ~0.15-0.25 m.
CEILING_LAND_BELOW_M = 0.05
CEILING_KILL_MARGIN_M = 0.15
# Height hold on the rangefinder: GUIDED holds the EKF's height, and the EKF's height can be off by tens of cm
# (2026-11-25: on the floor the MTF-01 reads below its 1 cm minimum, so the EKF starts on the barometer and only
# settles onto the rangefinder a few seconds after lift-off - the drone sank from 0.38 to 0.08 m during a hold).
# So the program tracks where the floor is in the EKF's frame (EKF z + rangefinder height, low-pass filtered) and
# keeps the GUIDED target at floor - requested height, nudging it at most HEIGHT_HOLD_STEP_M at a time.
HEIGHT_HOLD_DEADBAND_M = 0.03
HEIGHT_HOLD_STEP_M = 0.03     # (was 0.02; too slow for a 0.07 m/s creep from an EKF vz bias, 2026-11-29 18:03)
# (per HEIGHT_HOLD_PERIOD_S; 0.05 swung the height 0.12-0.44 m, 2026-11-29)
HEIGHT_HOLD_PERIOD_S = 0.3
HEIGHT_HOLD_LEAD_S = 0.8         # steer on where the height is heading (rangefinder rate x this): GUIDED lags ~1 s, and
                                 # steering on the height alone still swung it 0.22-0.44 m (2026-11-29 20:10)
HEIGHT_HOLD_GAIN = 0.2           # target moves this fraction of the height error per period (capped at the step): fixed
                                 # 3 cm steps against GUIDED's ~1 s lag swung the height 0.17-0.41 m (2026-11-29 19:55)
# 2026-11-29: after a prop-wash-corrupted floor phase the EKF vertical speed was biased (+0.07 m/s "sinking" while its
# height was steady) and GUIDED parked the drone 0.13 m above its target; placing the target at floor - height never
# corrected that. So the hold now steers by the rangefinder itself: too high -> target down, too low -> target up,
# within HEIGHT_HOLD_MAX_OFFSET_M of the floor-based target.
HEIGHT_HOLD_MAX_OFFSET_M = 0.12  # 0.3 wound up while a tether line held the drone high, then it sank to 8 cm (2026-11-29)
HEIGHT_HOLD_STEADY_MS = 0.2      # only steer while the rangefinder height is steady (not while climbing to it)
FLOOR_FILTER = 0.2          # per 10 Hz position sample (~0.5 s time constant)
MIN_VALID_RANGE_M = 0.05    # below this the rangefinder is too close to the floor to trust for the floor estimate
# Landed but still armed: on 2026-11-25 ArduPilot's land detector never fired after a LAND on the tether, the motors
# idled on the floor, and the program timed out and exited leaving the drone armed. The program now stops the motors
# itself once the rangefinder shows the drone on the floor for GROUND_DISARM_S while in LAND (or when it exits).
# EKF source sets (real_drone.parm): set 1 = barometer height, used on the floor where the MTF-01 is below its 2 cm
# minimum; set 2 = rangefinder height, switched to once airborne. Near the floor the barometer's vertical speed is
# thrown +/-0.2 m/s by the drone's own prop wash (2026-11-25: pinned at the tether one flight, sank to the floor the
# next) and ArduPilot's climb-rate loop trusts it, so in the air the height must come from the rangefinder.
# Set 1 also has NO optical flow: on the floor the MTF-01 sits at 0-2 cm, and when it read 2 cm the EKF fused the
# flow from there and its height estimate swung +/-0.45 m on a still drone (evening 2026-11-25). Set 2 (flow velocity
# + rangefinder height) is selected as soon as the rangefinder shows the drone FLOW_SOURCE_MIN_HEIGHT_M up.
# 2026-11-29: the slow take-off now selects set 2 on the floor just before arming instead (the barometer read 1.3 m high
# in spin-up prop wash); set 1 stays for the disarmed drone and the pre-flight check, and the switch at
# FLOW_SOURCE_MIN_HEIGHT_M remains as a fallback.
BARO_SOURCE_SET, RANGEFINDER_SOURCE_SET = 1, 2
FLOW_SOURCE_MIN_HEIGHT_M = 0.06   # just above RNGFND1_MIN (0.05 m), so the EKF accepts the rangefinder at once
# Drift damping in the slow take-off: until the hand-over nothing holds position (GUIDED_NOGPS holds attitude only),
# and on 2026-11-25 the drone drifted ~0.6 m forward in those 2-3 s; position hold then held that spot against the
# tether's back line, leaning ever further forward. So tilt gently against the EKF's (optical-flow) velocity.
DRIFT_DAMP_DEG_PER_MS = 12.0     # tilt per m/s of drift
DRIFT_DAMP_MAX_DEG = 5.0
DRIFT_DAMP_MIN_HEIGHT_M = 0.03   # below this the flow velocity is not trusted
DRIFT_DAMP_FILTER = 0.4          # per 10 Hz sample
SOURCE_SWITCH_SETTLE_S = 0.6
# EKF position resets: switching the height source makes the EKF jump its position in one step (2026-11-28: z jumped
# 1.0 m at the slow take-off's hand-over, as 0.75 m of prop-wash barometer error was dropped). The GUIDED target is in
# the EKF frame, so it was left ~1 m too high and the drone climbed to the ceiling. A step between two position samples
# that the EKF's own velocity can't explain is a reset: the target and the floor estimate are moved by the same step.
EKF_RESET_JUMP_M = 0.15
# ...but with EK3_RNG_M_NSE 0.1 the EKF slides onto the rangefinder over ~2 s instead (2026-11-29: the floor it implied
# moved 0.25 m after the switch, 0.15 m of it after the hand-over, so "0.3 m" became 0.45 m and it hit the ceiling).
# So the hand-over to GUIDED waits, holding height in GUIDED_NOGPS, until the floor the EKF implies (EKF z + rangefinder)
# is steady: it moves less than FLOOR_SETTLE_TOL_M within FLOOR_SETTLE_WINDOW_S, or FLOOR_SETTLE_MAX_S has passed.
FLOOR_SETTLE_TOL_M = 0.03
FLOOR_SETTLE_WINDOW_S = 0.5
FLOOR_SETTLE_MAX_S = 3.0
PAD_TAKEOFF = True               # from a launch pad, use ArduPilot's GUIDED take-off (see _pad_takeoff)
PAD_GROUND_RANGE_M = 0.03       # resting rangefinder reading at/above this = on a launch pad (valid from the start)
# A flight controller that has flown since it booted keeps a stale height estimate on the floor (2026-11-29: 0.32 m,
# then 0.99 m before the next take-offs), and spin-up prop wash plus the rangefinder switch added 0.5-1.3 m more: the
# 1.5 m altitude fence (measured from the origin) was breached at 9-14 cm and ArduPilot landed the drone by itself.
# Refuse to take off until it has been restarted.
STALE_FLOOR_HEIGHT_M = 0.15
LIFTOFF_HEIGHT_M = 0.03          # rangefinder height that counts as off the floor (for the log)
GROUND_HEIGHT_M = 0.05
GROUND_DISARM_S = 3.0
# ...or, in LAND, resting still and low with the motors at idle: on 2026-11-25 (evening) the drone came to rest
# tilted 9.5 deg on a tether line, the rangefinder read 9 cm, and the motors idled for ~100 s before the exit check.
LANDED_MAX_HEIGHT_M = 0.15
LANDED_MAX_CLIMB_MS = 0.1
IDLE_MOTOR_PWM = 1300            # all four motors at or below this = idling (hover is ~1400-1700 us)
LAND_TIMEOUT_S = 60
EKF_HAS_POS_REL = ML.EKF_POS_HORIZ_REL | ML.EKF_POS_HORIZ_ABS
EKF_HAS_POS_PRED = EKF_HAS_POS_REL | ML.EKF_PRED_POS_HORIZ_REL | ML.EKF_PRED_POS_HORIZ_ABS


class Drone:
    def __init__(self, connection="tcp:127.0.0.1:5760", log=print, connect_timeout=30, slow_takeoff=None,
                 max_height_m=None):
        """slow_takeoff: None = use it only when the EKF has no position on the ground (the real drone),
        True = always (tests), False = never. max_height_m: rangefinder height ceiling (None = no ceiling)."""
        self.log = log
        self.max_height_m = max_height_m
        self.slow_takeoff = slow_takeoff
        deadline = time.time() + connect_timeout
        while True:                                   # SITL may still be starting up
            try:
                self.m = mavutil.mavlink_connection(connection, source_system=255, source_component=190)
                break
            except OSError:
                if time.time() > deadline:
                    raise
                time.sleep(0.5)
        # Wait for the flight controller itself: over WiFi, DroneBridge also sends heartbeats (as a
        # telemetry radio), and locking onto those would send every command to the ESP32 instead.
        hb, deadline = None, time.time() + connect_timeout
        while hb is None and time.time() < deadline:
            msg = self.m.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
            if msg is not None and msg.autopilot != ML.MAV_AUTOPILOT_INVALID:
                hb = msg
        if hb is None:
            raise TimeoutError(f"no flight-controller heartbeat on {connection}")
        self.m.target_system, self.m.target_component = hb.get_srcSystem(), hb.get_srcComponent()
        # Heartbeats go out from a background thread so the link-loss failsafe stays armed while the
        # program waits for the next voice command; the lock stops two threads interleaving bytes.
        tx_lock, raw_write = threading.Lock(), self.m.write
        def locked_write(buf):
            with tx_lock:
                raw_write(buf)
        self.m.write = locked_write
        threading.Thread(target=self._heartbeats, daemon=True).start()
        self.x = self.y = self.z = self.yaw = self.roll = self.pitch = self.rel_alt = self.climb_ms = 0.0
        self.armed, self.mode, self.last_text, self.ekf_flags, self.no_gps = False, None, "", 0, False
        self.range_m, self.range_t = None, 0.0           # downward rangefinder (MTF-01) and when it last reported
        self.range_ground = None
        self.vx = self.vy = 0.0
        self.motor_max, self.motor_t = None, 0.0
        self.source_set = BARO_SOURCE_SET
        self._drift_v = (0.0, 0.0)
        self.target_height = None                        # requested height above the floor (rangefinder), if any
        self.floor_z = None                              # the floor's z in the EKF frame (EKF z + rangefinder height)
        self._tgt = None                                 # last GUIDED position target (x, y, z, yaw)
        self._last_pos = None                            # (boot time s, x, y, z) of the last position sample
        self._hh_t, self._rotating = 0.0, False
        for msg_id in (ML.MAVLINK_MSG_ID_LOCAL_POSITION_NED, ML.MAVLINK_MSG_ID_GLOBAL_POSITION_INT,
                       ML.MAVLINK_MSG_ID_ATTITUDE, ML.MAVLINK_MSG_ID_EKF_STATUS_REPORT,
                       ML.MAVLINK_MSG_ID_DISTANCE_SENSOR,
                       ML.MAVLINK_MSG_ID_SERVO_OUTPUT_RAW, ML.MAVLINK_MSG_ID_ATTITUDE_TARGET,   # for the flight log
                       ML.MAVLINK_MSG_ID_VIBRATION):   # vibration + accel clipping: suspected cause of the climbs (2026-11-25)
            self._cmd(ML.MAV_CMD_SET_MESSAGE_INTERVAL, msg_id, 100_000)          # 10 Hz
        # attitude and motor outputs faster, to see the lift-off pitch oscillation (2026-11-25) in the flight log
        for msg_id in (ML.MAVLINK_MSG_ID_ATTITUDE, ML.MAVLINK_MSG_ID_SERVO_OUTPUT_RAW):
            self._cmd(ML.MAV_CMD_SET_MESSAGE_INTERVAL, msg_id, 25_000)           # 40 Hz
        self._update(1.0)
        self.ensure_ekf_failsafe()

    # ---------- plumbing ----------
    def _heartbeats(self):
        while True:
            try:
                self.m.mav.heartbeat_send(ML.MAV_TYPE_GCS, ML.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            except OSError:                            # link down: keep trying, the failsafe will act
                pass
            time.sleep(HEARTBEAT_S)

    def _cmd(self, command, *p):
        p = list(p) + [0] * (7 - len(p))
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component, command, 0, *p)

    def _update(self, duration=0.1):
        end = time.time() + duration
        while True:
            msg = self.m.recv_match(blocking=True, timeout=max(0.0, end - time.time()))
            if msg is None:
                return
            t = msg.get_type()
            if t == "LOCAL_POSITION_NED":
                self._check_ekf_reset(msg)
                self.x, self.y, self.z = msg.x, msg.y, msg.z
                self.vx, self.vy = msg.vx, msg.vy
                self.climb_ms = -msg.vz                       # NED: negative vz is climbing
                if not self.armed:
                    self.floor_z = None
                elif self._range_fresh() and self.range_ground is not None and self.height_m() >= MIN_VALID_RANGE_M:
                    f = self.z + self.height_m()                 # NED: the floor is height_m below the drone
                    self.floor_z = f if self.floor_z is None else self.floor_z + FLOOR_FILTER * (f - self.floor_z)
            elif t == "ATTITUDE":
                self.roll, self.pitch, self.yaw = msg.roll, msg.pitch, msg.yaw
                tilt = math.degrees(max(abs(msg.roll), abs(msg.pitch)))
                self.peak_tilt = max(getattr(self, "peak_tilt", 0.0), tilt) if self.armed else 0.0
            elif t == "EKF_STATUS_REPORT":
                self.ekf_flags = msg.flags
            elif t == "DISTANCE_SENSOR" and msg.orientation == ML.MAV_SENSOR_ROTATION_PITCH_270:
                self.range_m, self.range_t = msg.current_distance / 100.0, time.time()
                if not self.armed:
                    self.range_ground = self.range_m          # the sensor's reading when sitting on the floor
            elif t == "SERVO_OUTPUT_RAW":
                self.motor_max = max(msg.servo1_raw, msg.servo2_raw, msg.servo3_raw, msg.servo4_raw)
                self.motor_t = time.time()
                if not hasattr(self, "_motor_hist"):
                    self._motor_hist = collections.deque(maxlen=1200)   # ~30 s
                self._motor_hist.append((self.motor_t, msg.servo1_raw, msg.servo2_raw, msg.servo3_raw, msg.servo4_raw))
            elif t == "GLOBAL_POSITION_INT":
                self.rel_alt = msg.relative_alt / 1000.0
            elif t == "HEARTBEAT" and msg.autopilot != ML.MAV_AUTOPILOT_INVALID:   # FC only, not GCS/radio
                self.armed = bool(msg.base_mode & ML.MAV_MODE_FLAG_SAFETY_ARMED)
                self.ever_armed = getattr(self, "ever_armed", False) or self.armed
                self.mode = mavutil.mode_string_v10(msg)
            elif t == "STATUSTEXT":
                self.last_text = msg.text
            if time.time() >= end:
                return

    def _range_fresh(self):
        return self.range_m is not None and time.time() - self.range_t < 0.5

    def height_m(self):
        """Height above the floor: from the downward rangefinder when it is reporting (the barometer drifts by
        metres indoors and is fooled by prop wash near the ground), otherwise the barometric height."""
        if self._range_fresh() and self.range_ground is not None:
            return max(0.0, self.range_m - self.range_ground)
        return self.rel_alt

    def _tilt_deg(self):
        """The largest tilt seen since the last call (not just the latest sample), in degrees."""
        now = math.degrees(max(abs(self.roll), abs(self.pitch)))
        peak = max(now, getattr(self, "peak_tilt", 0.0))
        self.peak_tilt = now
        return peak

    def _check_upright(self):
        """Flip protection for every step: a hovering/moving quad never tilts this far, so stop the motors
        (the first real take-off flipped and still 'reached' its altitude on the way over). Also enforces
        the height ceiling, if one is set."""
        tilt = self._tilt_deg()
        if self.armed and tilt > FLIP_LIMIT_DEG:
            self.kill()
            raise RuntimeError(f"tilted {tilt:.0f} deg - motors stopped")
        self._check_ceiling()

    def _check_ceiling(self):
        """Above max_height_m (measured by the rangefinder): LAND, and stay with it until it is down; above
        max_height_m + CEILING_KILL_MARGIN_M at any point: stop the motors."""
        if not (self.max_height_m and self.armed and self._range_fresh()):
            return
        if self.height_m() < self.max_height_m - CEILING_LAND_BELOW_M:
            return
        if self.height_m() > self.max_height_m + CEILING_KILL_MARGIN_M:
            self.kill()
            raise RuntimeError(f"{self.height_m():.2f} m, above the {self.max_height_m:g} m ceiling - motors stopped")
        self.log(f"  {self.height_m():.2f} m: at the {self.max_height_m:g} m height ceiling - landing")
        self.m.set_mode(self.m.mode_mapping()["LAND"])
        def above_kill_height():
            if self._range_fresh() and self.height_m() > self.max_height_m + CEILING_KILL_MARGIN_M:
                self.kill()
                raise RuntimeError(f"{self.height_m():.2f} m during the ceiling landing - motors stopped")
        self._wait_disarmed(30, "ceiling landing", each=above_kill_height)
        raise RuntimeError(f"reached the {self.max_height_m:g} m height ceiling - landed")

    def _wait(self, cond, timeout, what):
        end = time.time() + timeout
        while not cond():
            if time.time() > end:
                raise TimeoutError(f"{what} (last vehicle message: {self.last_text!r})")
            self._update(0.2)
            self._check_upright()
            self._height_hold()
        self._check_upright()

    def on_ground(self):
        """True when the downward rangefinder shows the drone sitting on the floor."""
        return self._range_fresh() and self.range_ground is not None and self.height_m() <= GROUND_HEIGHT_M

    def _resting_in_land(self):
        """In LAND, low, not moving vertically and every motor at idle: landed, even if the rangefinder does not read
        0 (resting tilted on something) and ArduPilot's own land detector has not fired."""
        return (self.mode == "LAND" and self._range_fresh() and self.range_ground is not None
                and self.height_m() <= LANDED_MAX_HEIGHT_M and abs(self.climb_ms) < LANDED_MAX_CLIMB_MS
                and self.motor_max is not None and time.time() - self.motor_t < 1.0
                and self.motor_max <= IDLE_MOTOR_PWM)

    def _stop_motors_on_ground(self, why):
        self.log(f"  {why} - stopping the motors")
        for _ in range(5):
            self.kill()
            self._update(0.5)
            if not self.armed:
                return True
        return False

    def _wait_disarmed(self, timeout, what, each=None):
        """Wait for the disarm that follows a LAND. If ArduPilot keeps the motors running although the rangefinder
        shows the drone on the floor for GROUND_DISARM_S, disarm it ourselves; never leave it armed on the floor."""
        end, since = time.time() + timeout, None
        while self.armed:
            self._update(0.2)
            tilt = self._tilt_deg()
            if self.armed and tilt > FLIP_LIMIT_DEG:
                self.kill()
                raise RuntimeError(f"tilted {tilt:.0f} deg while landing - motors stopped")
            if each:
                each()
            if self.armed and (self.on_ground() or self._resting_in_land()):
                since = since or time.time()
                if time.time() - since >= GROUND_DISARM_S and \
                        self._stop_motors_on_ground(f"landed for {GROUND_DISARM_S:g} s but still armed"):
                    return
            else:
                since = None
            if self.armed and time.time() > end:
                if (self.on_ground() or self._resting_in_land()) and \
                        self._stop_motors_on_ground("landing timed out on the floor"):
                    return
                raise TimeoutError(f"{what} (last vehicle message: {self.last_text!r})")

    def safe_stop(self):
        """Called when the program ends: never leave the drone armed. On the floor: stop the motors.
        In the air: LAND, then disarm as above."""
        if not getattr(self, "ever_armed", False):
            return "disarmed"                            # never armed in this run (e.g. the command was cancelled)
        self._update(0.5)
        if not self.armed:
            self._use_source_set(BARO_SOURCE_SET)        # e.g. a landing that timed out but then disarmed
            return "disarmed"
        if self.on_ground() or self._resting_in_land():
            self._stop_motors_on_ground("program ending with the drone armed on the floor")
            self._use_source_set(BARO_SOURCE_SET)        # leave it ready for the next take-off
            return "motors stopped on the floor"
        self.target_height = None
        self.m.set_mode(self.m.mode_mapping()["LAND"])
        self._wait_disarmed(LAND_TIMEOUT_S, "landing before exit")
        self._use_source_set(BARO_SOURCE_SET)
        return "landed and disarmed"

    def _check_ekf_reset(self, msg):
        """Follow an EKF position reset (see EKF_RESET_JUMP_M) with the GUIDED target and the floor estimate."""
        now, last = msg.time_boot_ms / 1000.0, getattr(self, "_last_pos", None)
        self._last_pos = (now, msg.x, msg.y, msg.z)
        if last is None or not 0 < now - last[0] < 1.0:
            return
        dt = now - last[0]
        step = [new - old - v * dt for new, old, v in zip((msg.x, msg.y, msg.z), last[1:], (msg.vx, msg.vy, msg.vz))]
        step = [d if abs(d) > EKF_RESET_JUMP_M else 0.0 for d in step]
        if not any(step):
            return
        dx, dy, dz = step
        if self.floor_z is not None:
            self.floor_z += dz
        if self._tgt is not None:
            x, y, z, yaw = self._tgt
            if self.armed and self.mode == "GUIDED":
                self._goto(x + dx, y + dy, z + dz, yaw)
            else:
                self._tgt = (x + dx, y + dy, z + dz, yaw)
        self.log(f"  EKF position reset ({dx:+.2f}, {dy:+.2f}, {dz:+.2f} m): target moved with it")

    def _check_still_in_control(self, modes):
        """During the slow take-off: stop if the flight controller disarmed or took over (a fence or failsafe LAND).
        Never switch it back to GUIDED over its own LAND."""
        if not self.armed:
            raise RuntimeError(f"disarmed during the slow take-off (last vehicle message: {self.last_text!r})")
        if self.mode is not None and self.mode not in modes:
            mode = self.mode
            if mode == "LAND":
                self._wait_disarmed(LAND_TIMEOUT_S, "the flight controller's own landing")
            raise RuntimeError(f"the flight controller switched to {mode} during the slow take-off "
                               f"(last vehicle message: {self.last_text!r})")

    def _wait_ekf_height_settled(self, send_hold):
        """Hold height (send_hold each 0.1 s) until the EKF height has settled onto the rangefinder (FLOOR_SETTLE_*)."""
        if not self._rangefinder_source_set_available():
            return 0.0
        if (getattr(self, "range_ground", None) or 0.0) >= PAD_GROUND_RANGE_M:
            # launch pad: the rangefinder was valid before take-off, so the EKF height never slid - waiting only let the
            # climb carry on (2026-11-29: 0.9 s here took it from 0.07 to 0.37 m)
            return 0.0
        t0, floors = time.time(), []
        while time.time() - t0 < FLOOR_SETTLE_MAX_S:
            send_hold()
            self._update(0.1)
            self._check_upright()
            self._check_still_in_control(("GUIDED_NOGPS",))
            if self.height_m() >= HANDOVER_MAX_ALT_M:     # still rising: GUIDED (with a position) holds it better
                self.log(f"  {self.height_m():.2f} m while waiting for the EKF height - handing over now")
                break
            now = time.time()
            if self._range_fresh() and self.height_m() >= MIN_VALID_RANGE_M:
                floors.append((now, self.z + self.height_m()))
            recent = [f for t, f in floors if t >= now - FLOOR_SETTLE_WINDOW_S]
            if (floors and floors[0][0] <= now - FLOOR_SETTLE_WINDOW_S and len(recent) >= 3
                    and max(recent) - min(recent) < FLOOR_SETTLE_TOL_M):
                break
        waited = time.time() - t0
        self.floor_z = None                              # learn the floor afresh from the settled EKF height
        self.log(f"  EKF height settled on the rangefinder after {waited:.1f} s")
        return waited

    def _z_for_height(self, height):
        """EKF z that puts the drone `height` above the floor, or None if the floor isn't known yet."""
        return None if self.floor_z is None else self.floor_z - height

    def _height_hold(self):
        """Keep the GUIDED target at the requested rangefinder height (see HEIGHT_HOLD_* above)."""
        if (self.target_height is None or self._tgt is None or self._rotating
                or self.mode != "GUIDED" or not self._range_fresh()
                or time.time() - self._hh_t < HEIGHT_HOLD_PERIOD_S):
            return
        now, h = time.time(), self.height_m()
        prev, self._hh_prev = getattr(self, "_hh_prev", None), (now, h)
        if prev is None or now - prev[0] > 2.0 or abs(h - prev[1]) / max(now - prev[0], 1e-3) > HEIGHT_HOLD_STEADY_MS:
            return                                             # still climbing/descending to it: no correction
        x, y, z, yaw = self._tgt
        rate = (h - prev[1]) / max(now - prev[0], 1e-3)
        dz = h + HEIGHT_HOLD_LEAD_S * rate - self.target_height   # + = (heading) too high: the target z goes up (down)
        if abs(dz) < HEIGHT_HOLD_DEADBAND_M:
            return
        self._hh_t = now
        new_z = z + max(-HEIGHT_HOLD_STEP_M, min(HEIGHT_HOLD_STEP_M, HEIGHT_HOLD_GAIN * dz))
        base = self._z_for_height(self.target_height)
        if base is not None:
            new_z = max(base - HEIGHT_HOLD_MAX_OFFSET_M, min(base + HEIGHT_HOLD_MAX_OFFSET_M, new_z))
        if new_z != z:
            self._goto(x, y, new_z, yaw)

    def _goto(self, x, y, z, yaw):
        mask = (ML.POSITION_TARGET_TYPEMASK_VX_IGNORE | ML.POSITION_TARGET_TYPEMASK_VY_IGNORE |
                ML.POSITION_TARGET_TYPEMASK_VZ_IGNORE | ML.POSITION_TARGET_TYPEMASK_AX_IGNORE |
                ML.POSITION_TARGET_TYPEMASK_AY_IGNORE | ML.POSITION_TARGET_TYPEMASK_AZ_IGNORE |
                ML.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE)
        self.m.mav.set_position_target_local_ned_send(0, self.m.target_system, self.m.target_component,
                                                      ML.MAV_FRAME_LOCAL_NED, mask, x, y, z,
                                                      0, 0, 0, 0, 0, 0, yaw, 0)
        self._tgt = (x, y, z, yaw)

    def _dist(self, x, y, z):
        return math.dist((self.x, self.y, self.z), (x, y, z))

    # ---------- public ----------
    @contextlib.contextmanager
    def airborne_guard(self, interrupt_main=False):
        """While the program waits for the next command (voice prompt, recording, transcription, confirmation) with
        the drone in the air, keep the flip protection, the height ceiling and the height hold running in the
        background. A failure there (ceiling landing, flip cut) is re-raised when the wait ends. interrupt_main: end
        the wait at once (Ctrl+C on the main thread) rather than when the user next presses Enter - 2026-12-01 the
        motors were cut while the prompt sat waiting, and for 37 s nothing read the telemetry or wrote the log."""
        if not self.armed:
            yield
            return
        stop, errors = threading.Event(), []
        main = threading.main_thread().ident if interrupt_main else None
        def watch():
            try:
                while not stop.is_set() and self.armed:
                    self._update(0.2)
                    self._check_upright()
                    self._height_hold()
            except BaseException as e:               # report it once the wait ends
                errors.append(e)
                self.log(f"  while waiting for the next command: {e}")
                if main is not None and not stop.is_set():
                    signal.pthread_kill(main, signal.SIGINT)
                while not stop.is_set():              # keep reading the telemetry (and logging) until the wait ends
                    self._update(0.2)
        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        try:
            yield
        except KeyboardInterrupt:
            if errors:                                # our own interrupt: report the real failure, not "bye"
                raise errors[0] from None
            raise
        finally:
            stop.set()
            thread.join(2.0)
        if errors:
            raise errors[0]

    def state(self):
        self._update(0.3)
        airborne = self.armed and self.height_m() > 0.15
        # airborne: the height it is holding (the target), not the latest reading, which wobbles +-5 cm around it
        held = getattr(self, "target_height", None)
        return State(airborne=airborne, altitude_m=held if airborne and held else max(self.height_m(), 0.0))

    def set_mode(self, name):
        self.m.set_mode(self.m.mode_mapping()[name])
        self._wait(lambda: self.mode == name, 10, f"mode change to {name}")

    def ensure_origin(self):
        """Without GPS the EKF has no origin, and ArduPilot then refuses GUIDED flight. Give it one;
        the location is arbitrary indoors (only local positions are used). A no-op when one exists,
        and never done when a GPS is fitted: an origin set before GPS lock would fight the GPS."""
        self.no_gps = self._param("GPS1_TYPE", None) == 0
        self._cmd(ML.MAV_CMD_REQUEST_MESSAGE, ML.MAVLINK_MSG_ID_GPS_GLOBAL_ORIGIN)
        if self.m.recv_match(type="GPS_GLOBAL_ORIGIN", blocking=True, timeout=2) is not None:
            return
        if not self.no_gps:
            return                                     # GPS fitted (or unknown): the EKF sets its own origin on lock
        for _ in range(5):
            self.m.mav.set_gps_global_origin_send(self.m.target_system, int(1.3521e7), int(103.8198e7), 0)
            self._cmd(ML.MAV_CMD_REQUEST_MESSAGE, ML.MAVLINK_MSG_ID_GPS_GLOBAL_ORIGIN)
            if self.m.recv_match(type="GPS_GLOBAL_ORIGIN", blocking=True, timeout=2) is not None:
                self.log("  set EKF origin (no GPS)")
                return
        raise TimeoutError("the drone did not accept an EKF origin")

    def arm(self, timeout=120):
        """GUIDED + arm, retrying: both are refused until the EKF has a position estimate."""
        self.ensure_origin()
        end = time.time() + timeout
        while not (self.armed and self.mode == "GUIDED"):
            if time.time() > end:
                raise TimeoutError(f"could not enter GUIDED and arm (last vehicle message: {self.last_text!r})")
            if self.mode != "GUIDED":
                self.m.set_mode(self.m.mode_mapping()["GUIDED"])
            else:
                self._cmd(ML.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            self._update(2.0)

    def _rangefinder_source_set_available(self):
        """True when EKF source set 2 is configured for flight (flow velocity and/or rangefinder height)."""
        if not hasattr(self, "_rng_src2"):
            self._rng_src2 = self._param("EK3_SRC2_VELXY", 0) == 5 or self._param("EK3_SRC2_POSZ", 0) == 2
        return self._rng_src2

    def _use_source_set(self, n):
        """Select EKF source set n (MAV_CMD_SET_EKF_SOURCE_SET); a no-op unless set 2 is configured for rangefinder height."""
        if not self._rangefinder_source_set_available():
            return
        self._cmd(ML.MAV_CMD_SET_EKF_SOURCE_SET, n)
        self.source_set = n
        self.log(f"  sensors: {'optical flow + rangefinder height' if n == RANGEFINDER_SOURCE_SET else 'barometer height, no flow'}")
        self._update(SOURCE_SWITCH_SETTLE_S)
        self.floor_z = None                              # the EKF height may have been reset: re-learn the floor

    def takeoff(self, altitude_m):
        self._tgt = None                                 # nothing left over from an earlier flight
        self.ensure_origin()
        self._use_source_set(BARO_SOURCE_SET)            # steady on the floor
        self._update(1.0)
        if not self.armed and abs(self.z) > STALE_FLOOR_HEIGHT_M:
            raise RuntimeError(f"the flight controller's height estimate reads {-self.z:+.2f} m on the floor (left over "
                               "from an earlier flight) - restart it: unplug and replug the battery, wait ~1 min, "
                               "then run tools/preflight.py")
        if self.slow_takeoff and PAD_TAKEOFF and self._on_launch_pad():
            return self._pad_takeoff(altitude_m)
        if self.slow_takeoff or (self.slow_takeoff is None and self.no_gps and not self.ekf_flags & EKF_HAS_POS_PRED):
            return self._slow_takeoff(altitude_m)
        self.arm()
        self._cmd(ML.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, altitude_m)
        self._wait(lambda: self.height_m() >= CLIMB_FRACTION * altitude_m, 30, "takeoff")
        self._use_source_set(RANGEFINDER_SOURCE_SET)
        self.target_height = altitude_m
        self.hold(0)                                     # re-target in the rangefinder frame
        return {"target_alt_m": altitude_m, "achieved_alt_m": round(self.height_m(), 3)}

    def _on_launch_pad(self):
        """Resting on a launch pad: the rangefinder reads (>= PAD_GROUND_RANGE_M) before take-off, so with the
        rangefinder source set the EKF has a height, and the flow a position, on the ground."""
        if not (self._range_fresh() and (self.range_ground or 0.0) >= PAD_GROUND_RANGE_M
                and self._rangefinder_source_set_available()):
            return False
        self._use_source_set(RANGEFINDER_SOURCE_SET)
        self._update(1.0)
        if self.ekf_flags & EKF_HAS_POS_REL:
            return True
        self._use_source_set(BARO_SOURCE_SET)
        return False

    def _pad_takeoff(self, altitude_m):
        """ArduPilot's own GUIDED take-off from the launch pad (2026-11-29: the program's GUIDED_NOGPS climb-rate
        take-off surged off the pad at 0.5-0.6 m/s to 0.4-0.57 m every time - the EKF height lags the rangefinder,
        so ArduPilot's climb-rate loop over-drove it). The take-off spools up, releases from the ground and climbs
        on a jerk-limited path; then the target is re-referenced to the rangefinder and the height hold takes over."""
        self.log("  launch pad: ArduPilot take-off on rangefinder height and flow position")
        self.arm()
        start_xy, t_cmd = (self.x, self.y), time.time()
        self._cmd(ML.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, altitude_m)
        self._wait(lambda: self.height_m() >= CLIMB_FRACTION * altitude_m - 0.03, 30, "take-off from the pad")
        settle_end = time.time() + 1.0
        self._wait(lambda: time.time() >= settle_end, 3, "take-off from the pad")
        self._goto(self.x, self.y, self.z - (altitude_m - self.height_m()), self.yaw)   # re-reference: NED, up = -
        self.target_height = altitude_m
        self._wait(lambda: abs(self.height_m() - altitude_m) <= (1 - CLIMB_FRACTION) * altitude_m + 0.03, 10,
                   "take-off from the pad")
        self._check_motor_swing(t_cmd + MOTOR_SWING_FROM_S)
        drift = math.dist(start_xy, (self.x, self.y))
        if drift > TAKEOFF_MAX_DRIFT_M:
            raise RuntimeError(f"the take-off ended {drift:.2f} m from the pad (more than {TAKEOFF_MAX_DRIFT_M:g} m) - "
                               "something went wrong: landing")
        return {"target_alt_m": altitude_m, "achieved_alt_m": round(self.height_m(), 3), "pad_takeoff": True,
                "takeoff_drift_m": round(drift, 3)}

    def _motor_swing_us(self, since, window_s=2.0):
        """Largest standard deviation, over any window_s block since `since`, of the roll (right - left) and pitch
        (front - back) motor-output differences, in us; None without enough samples. Outputs 1-4 = rear-right,
        front-right, rear-left, front-left."""
        q = [m for m in getattr(self, "_motor_hist", ()) if m[0] >= since]
        def sd(v):
            mu = sum(v) / len(v)
            return math.sqrt(sum((x - mu) ** 2 for x in v) / len(v))
        worst, start = None, since
        while True:
            block = [m for m in q if start <= m[0] < start + window_s]
            if len(block) >= 10:
                rl = [(a + b) - (c + d) for _, a, b, c, d in block]
                fb = [(b + d) - (a + c) for _, a, b, c, d in block]
                worst = max(worst or 0.0, sd(rl), sd(fb))
            start += window_s
            if not q or start > q[-1][0]:
                return worst

    def _check_motor_swing(self, since):
        swing = self._motor_swing_us(since)
        if swing is not None and swing > MOTOR_SWING_MAX_US:
            raise RuntimeError(f"the motors are swinging +-{swing:.0f} us to hold it level (healthy: ~30 us) - something is "
                               "loose or flexing (motor screws, frame arms, flight-controller stack, battery strap) or a "
                               "prop is damaged: landing; check it before flying again")

    def _param(self, name, default):
        for _ in range(3):
            self.m.mav.param_request_read_send(self.m.target_system, self.m.target_component, name.encode(), -1)
            p = self.m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1.5)
            if p is not None and p.param_id == name:
                return p.param_value
        return default

    def _abort_slow_takeoff(self, why, level=None):
        if level is not None:                          # stop the climb at once, before the mode change lands
            for _ in range(5):                         # 0.3: a descent request, or (throttle mode) below the hover
                self.m.mav.set_attitude_target_send(0, self.m.target_system, self.m.target_component, 7,
                                                    level, 0, 0, 0, getattr(self, "_abort_thrust", 0.3))
                self._update(0.1)
        self.m.set_mode(self.m.mode_mapping()["LAND"])
        self._wait_disarmed(30, "landing after an aborted slow take-off")
        self._use_source_set(BARO_SOURCE_SET)
        raise RuntimeError(f"slow take-off aborted and landed: {why}")

    def _set_param(self, name, value):
        for _ in range(3):
            self.m.mav.param_set_send(self.m.target_system, self.m.target_component, name.encode(), float(value),
                                      ML.MAV_PARAM_TYPE_REAL32)
            if abs(self._param(name, float("nan")) - value) < 1e-3:
                return
        raise TimeoutError(f"could not set {name} to {value}")

    def ensure_ekf_failsafe(self):
        """Put the EKF failsafe back if an earlier slow take-off was interrupted before restoring it."""
        if self._param("FS_EKF_THRESH", FS_EKF_THRESH_NORMAL) == 0:
            self._set_param("FS_EKF_THRESH", FS_EKF_THRESH_NORMAL)
            self.log(f"  restored the EKF failsafe (FS_EKF_THRESH {FS_EKF_THRESH_NORMAL})")

    def _slow_takeoff(self, altitude_m):
        """Arm in GUIDED_NOGPS, climb level at SLOW_CLIMB_MS, hand over to GUIDED once the EKF has a
        flow position above HANDOVER_MIN_ALT_M, then finish the climb with position hold."""
        self.log("  slow take-off: no position on the ground, climbing level until the flow sees the floor")
        self._set_param("FS_EKF_THRESH", 0)
        try:
            return self._slow_takeoff_inner(altitude_m)
        finally:
            try:
                self._set_param("FS_EKF_THRESH", FS_EKF_THRESH_NORMAL)
            except (OSError, TimeoutError):
                pass                                   # link gone: ensure_ekf_failsafe() fixes it on reconnect

    @staticmethod
    def _quaternion(roll, pitch, yaw):
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]

    def _damped_attitude(self, yaw):
        """Level attitude at `yaw`, tilted up to DRIFT_DAMP_MAX_DEG against the EKF's horizontal velocity."""
        flow_in_use = (not self._rangefinder_source_set_available()) or self.source_set == RANGEFINDER_SOURCE_SET
        if not (flow_in_use and self.height_m() >= DRIFT_DAMP_MIN_HEIGHT_M and self.ekf_flags & ML.EKF_VELOCITY_HORIZ):
            self._drift_v = (0.0, 0.0)
            return self._quaternion(0.0, 0.0, yaw)
        fwd = self.vx * math.cos(self.yaw) + self.vy * math.sin(self.yaw)        # body frame, m/s
        right = -self.vx * math.sin(self.yaw) + self.vy * math.cos(self.yaw)
        f0, r0 = self._drift_v
        self._drift_v = (f0 + DRIFT_DAMP_FILTER * (fwd - f0), r0 + DRIFT_DAMP_FILTER * (right - r0))
        lim = math.radians(DRIFT_DAMP_MAX_DEG)
        k = math.radians(DRIFT_DAMP_DEG_PER_MS)
        pitch = max(-lim, min(lim, k * self._drift_v[0]))        # moving forward -> nose up (ArduPilot: + is nose up)
        roll = max(-lim, min(lim, -k * self._drift_v[1]))        # moving right -> roll left
        return self._quaternion(roll, pitch, yaw)

    def _slow_takeoff_inner(self, altitude_m):
        # Rangefinder height from the floor up (2026-11-29: in spin-up prop wash the barometer read 1.3 m high, the
        # climb-rate control saw "climbing" and cut the throttle, the drone sat 4 s then leapt off the floor). On the
        # ground the MTF-01 is below its 2 cm minimum and the EKF fuses a fixed on-ground range instead
        # (AP_NavEKF3_Measurements.cpp readRangeFinder), so its height stays put whatever the prop wash does.
        self._use_source_set(RANGEFINDER_SOURCE_SET)
        self.set_mode("GUIDED_NOGPS")
        end = time.time() + 30
        while not self.armed:
            if time.time() > end:
                raise TimeoutError(f"could not arm in GUIDED_NOGPS (last vehicle message: {self.last_text!r})")
            self._cmd(ML.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            self._update(2.0)
        # in GUIDED_NOGPS the thrust field is a climb-rate request (0.5 = hold, 1.0 = +WP_SPD_UP m/s), or with
        # GUID_OPTIONS bit 3 a throttle level that the program controls itself (see GUID_THRUST_AS_THRUST)
        wp_up = self._param("WP_SPD_UP", 2.5)
        thrust = 0.5 + SLOW_CLIMB_MS / (2 * wp_up)
        thrust_mode = bool(int(self._param("GUID_OPTIONS", 0) or 0) & GUID_THRUST_AS_THRUST)
        hover = self._param("MOT_THST_HOVER", 0.3) or 0.3
        thr = {"T": THR_START_FRAC * hover, "lift": None, "i": 0.0, "t": time.time(), "maxed": None}
        self._abort_thrust = 0.5 * hover if thrust_mode else 0.3
        if thrust_mode:
            self.log(f"  throttle-controlled take-off (hover throttle {hover:.2f})")
        yaw = self.yaw
        level = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]        # roll 0, pitch 0, current heading
        ignore_rates = (ML.ATTITUDE_TARGET_TYPEMASK_BODY_ROLL_RATE_IGNORE | ML.ATTITUDE_TARGET_TYPEMASK_BODY_PITCH_RATE_IGNORE |
                        ML.ATTITUDE_TARGET_TYPEMASK_BODY_YAW_RATE_IGNORE)
        height = self.height_m                          # rangefinder: the baro read +0.74 m on the floor in prop wash
        end = time.time() + SLOW_TAKEOFF_TIMEOUT_S
        self._drift_v = (0.0, 0.0)
        start_xy = (self.x, self.y)
        armed_t, armed_z, lifted = time.time(), self.z, False
        rate_ref = {"t": time.time(), "h": height(), "rate": 0.0}
        def rng_rate():
            """Climb rate from the rangefinder over >= 0.2 s (the EKF under-reads the climb)."""
            now, h = time.time(), height()
            if now - rate_ref["t"] >= 0.2:
                rate_ref["rate"] = (h - rate_ref["h"]) / (now - rate_ref["t"])
                rate_ref["t"], rate_ref["h"] = now, h
            return rate_ref["rate"]
        def throttle(target_rate):
            """Throttle mode: ramp up on the pad, then PI on the rangefinder climb rate."""
            now = time.time()
            dt, thr["t"] = min(0.3, now - thr["t"]), now
            if thr["lift"] is None:
                if target_rate > 0:
                    thr["T"] = min(THR_MAX_FRAC * hover, thr["T"] + THR_RAMP_PER_S * dt)
                return thr["T"]
            err = target_rate - rng_rate()
            thr["i"] = max(-THR_I_MAX, min(THR_I_MAX, thr["i"] + THR_KI * err * dt))
            t_cmd = thr["lift"] * (1 - THR_LIFT_BACKOFF) + THR_KP * err + thr["i"]
            return max(THR_MIN_FRAC * thr["lift"], min(THR_MAX_FRAC * hover, t_cmd))
        def hold_thrust():
            return throttle(0.0) if thrust_mode else 0.5
        def climb_thrust():
            if thrust_mode:
                return throttle(SLOW_CLIMB_MS)
            # 2026-11-29: the climb-rate loop wound up on the pad and the drone shot off it at ~0.5 m/s; from lift-off,
            # correct the request by the rangefinder's climb rate (faster than SLOW_CLIMB_MS -> ask for less, or descend)
            if not lifted:
                return thrust
            req = SLOW_CLIMB_MS + CLIMB_RATE_GAIN * (SLOW_CLIMB_MS - rng_rate())
            return 0.5 + max(-BRAKE_MAX_MS, min(2 * SLOW_CLIMB_MS, req)) / (2 * wp_up)
        while True:
            self.m.mav.set_attitude_target_send(0, self.m.target_system, self.m.target_component, ignore_rates,
                                                self._damped_attitude(yaw), 0, 0, 0, climb_thrust())
            self._update(0.1)
            self._check_upright()
            if (self.source_set != RANGEFINDER_SOURCE_SET and self._rangefinder_source_set_available()
                    and self._range_fresh() and height() >= FLOW_SOURCE_MIN_HEIGHT_M):
                self._cmd(ML.MAV_CMD_SET_EKF_SOURCE_SET, RANGEFINDER_SOURCE_SET)    # flow + rangefinder height from here
                self.source_set = RANGEFINDER_SOURCE_SET
                self.floor_z = None
                self.log(f"  {height():.2f} m: sensors: optical flow + rangefinder height")
            self._check_still_in_control(("GUIDED_NOGPS",))
            if not lifted and self._range_fresh() and height() >= LIFTOFF_HEIGHT_M:
                lifted = True
                rate_ref.update(t=time.time(), h=height(), rate=0.0)
                thr["lift"] = thr["T"]
                self.log(f"  lift-off after {time.time() - armed_t:.1f} s; EKF height moved {armed_z - self.z:+.2f} m "
                         "on the floor" + (f"; throttle {thr['T']:.2f}" if thrust_mode else ""))
                if thrust_mode:
                    self._abort_thrust = THR_MIN_FRAC * thr["lift"]
            if thrust_mode and not lifted and thr["T"] >= THR_MAX_FRAC * hover:
                thr["maxed"] = thr["maxed"] or time.time()
                if time.time() - thr["maxed"] > THR_STUCK_S:
                    self._abort_slow_takeoff(f"no lift-off at {thr['T']:.2f} throttle ({THR_MAX_FRAC:g} x hover) - "
                                             "props, battery or a snagged line?", level)
            if height() >= HANDOVER_MIN_ALT_M and self.ekf_flags & EKF_HAS_POS_REL:
                break
            if height() >= HANDOVER_MAX_ALT_M:
                self._abort_slow_takeoff(f"no optical-flow position by {HANDOVER_MAX_ALT_M} m", level)
            if time.time() > end:
                self._abort_slow_takeoff(f"still below {HANDOVER_MIN_ALT_M} m or without a position after {SLOW_TAKEOFF_TIMEOUT_S} s", level)
        handover_alt = height()
        drift = math.dist(start_xy, (self.x, self.y))
        self.log(f"  flow position at {handover_alt:.2f} m - switching to GUIDED")
        # rangefinder height from here on (normally already selected early in the climb), holding height meanwhile
        if self._rangefinder_source_set_available() and self.source_set != RANGEFINDER_SOURCE_SET:
            self._cmd(ML.MAV_CMD_SET_EKF_SOURCE_SET, RANGEFINDER_SOURCE_SET)
            self.source_set = RANGEFINDER_SOURCE_SET
            self.log("  sensors: optical flow + rangefinder height")
            for _ in range(int(SOURCE_SWITCH_SETTLE_S / 0.1)):
                self.m.mav.set_attitude_target_send(0, self.m.target_system, self.m.target_component,
                                                    ignore_rates, self._damped_attitude(yaw), 0, 0, 0, hold_thrust())
                self._update(0.1)
                self._check_upright()
            self.floor_z = None
        # brake: the EKF under-reads the climb (2026-11-29: asked 0.15 m/s, climbed ~0.3 m/s and carried on to 0.42 m
        # during this wait), so ask for a descent as fast as the rangefinder shows it still rising
        def brake_thrust():
            if thrust_mode:
                return throttle(0.0)                   # the climb-rate PI brakes by itself
            return 0.5 - min(BRAKE_MAX_MS, max(0.0, rng_rate())) / (2 * wp_up)
        self._wait_ekf_height_settled(lambda: self.m.mav.set_attitude_target_send(
            0, self.m.target_system, self.m.target_component, ignore_rates, self._damped_attitude(yaw), 0, 0, 0,
            brake_thrust()))
        # Hold this height and keep asking: ArduPilot refuses GUIDED ("requires position") while the EKF
        # failsafe raised on the floor is still active, and it clears a moment after the flow starts.
        end = time.time() + HANDOVER_RETRY_S
        while self.mode != "GUIDED":
            self._check_still_in_control(("GUIDED_NOGPS", "GUIDED"))
            if time.time() > end:
                self._abort_slow_takeoff(f"GUIDED refused for {HANDOVER_RETRY_S} s after the hand-over "
                                         f"(last vehicle message: {self.last_text!r})", level)
            self.m.set_mode(self.m.mode_mapping()["GUIDED"])
            for _ in range(5):
                self.m.mav.set_attitude_target_send(0, self.m.target_system, self.m.target_component,
                                                    ignore_rates, self._damped_attitude(yaw), 0, 0, 0, hold_thrust())
                self._update(0.1)
                self._check_upright()
                if self.mode == "GUIDED":
                    break
        x, y, yaw = self.x, self.y, self.yaw
        h_cmd = height()
        while True:          # up in steps, or straight to the target if already above it (never from floor_z)
            h_cmd = min(altitude_m, h_cmd + FINAL_CLIMB_MS * HEIGHT_HOLD_PERIOD_S) if h_cmd < altitude_m else altitude_m
            self._goto(x, y, self.z - (h_cmd - height()), yaw)          # NED: further up is more negative
            step_end = time.time() + HEIGHT_HOLD_PERIOD_S
            self._wait(lambda: time.time() >= step_end, 2, "climb after the slow take-off")
            if h_cmd >= altitude_m:
                break
        self.target_height = altitude_m                                   # from here the height hold keeps it there
        self._wait(lambda: abs(height() - altitude_m) <= (1 - CLIMB_FRACTION) * altitude_m + 0.03, 10,
                   "climb after the slow take-off")
        return {"target_alt_m": altitude_m, "achieved_alt_m": round(height(), 3),
                "slow_takeoff": True, "handover_alt_m": round(handover_alt, 3), "takeoff_drift_m": round(drift, 3)}

    def move(self, direction, distance_m):
        fwd, right, down = {"forward": (1, 0, 0), "back": (-1, 0, 0), "right": (0, 1, 0),
                            "left": (0, -1, 0), "up": (0, 0, -1), "down": (0, 0, 1)}[direction]
        heading = self._tgt[3] if self._tgt is not None else self.yaw   # the commanded heading, not a wandering one
        c, s = math.cos(heading), math.sin(heading)
        tx = self.x + distance_m * (fwd * c - right * s)
        ty = self.y + distance_m * (fwd * s + right * c)
        if self.target_height is not None:
            self.target_height -= distance_m * down     # up/down moves change the held height
        if self._tgt is not None:                       # keep the height hold's correction
            tz = self._tgt[2] + distance_m * down
        else:
            tz = self._z_for_height(self.target_height) if self.target_height is not None else None
            if tz is None:
                tz = self.z + distance_m * down
        start, yaw = (self.x, self.y, self.z), heading
        self._goto(tx, ty, tz, yaw)
        # the height hold may nudge the target's z, so measure against the latest target
        self._wait(lambda: self._dist(*self._tgt[:3]) < POS_TOL_M, 15 + 8 * distance_m, f"move {direction}")
        self._update(SETTLE_S)                         # let it settle before measuring accuracy
        return {"target_m": distance_m, "achieved_m": round(math.dist(start, (self.x, self.y, self.z)) if down else math.dist(start[:2], (self.x, self.y)), 3),
                "final_error_m": round(self._dist(*self._tgt[:3]), 3),
                "heading_drift_deg": round(math.degrees(abs(math.atan2(math.sin(self.yaw - yaw), math.cos(self.yaw - yaw)))), 1)}

    def rotate(self, degrees):
        """Turn by stepping the heading inside the GUIDED position target (2026-11-29: with CONDITION_YAW the height
        hold had to be off - its resends carried the old heading - and the drone sank 0.33 -> 0.14 m in the turn; and
        keeping the measured end heading let a tethered drone wander 61-79 deg and the next move went 20 deg off).
        The commanded heading is kept afterwards, so position control keeps pulling the drone back onto it."""
        start = math.degrees(self.yaw)
        if self._tgt is None:
            self._goto(self.x, self.y, self.z, self.yaw)
        x, y, z, yaw0 = self._tgt
        target = yaw0 + math.radians(degrees)
        n = max(1, math.ceil(abs(degrees) / ROTATE_STEP_DEG))
        for i in range(1, n + 1):                      # small steps, so 270/360 turn the asked way
            x, y, z, _ = self._tgt                     # keep the height hold's latest z
            self._goto(x, y, z, yaw0 + math.radians(degrees) * i / n)
            step_end = time.time() + ROTATE_STEP_S
            self._wait(lambda: time.time() >= step_end, 2, "rotate")
        err = lambda: abs(math.degrees(math.atan2(math.sin(self.yaw - target), math.cos(self.yaw - target))))
        try:
            self._wait(lambda: err() < YAW_TOL_DEG, 8, "rotate")
        except TimeoutError:
            self.log(f"  heading still {err():.0f} deg off after the turn - holding the commanded heading")
        turned = (math.degrees(self.yaw) - start + 540) % 360 - 180
        return {"target_deg": degrees, "net_heading_change_deg": round(turned, 1)}

    def hold(self, seconds=None):
        z = self._z_for_height(self.target_height) if self.target_height is not None else None
        # keep holding the last target (2026-11-29: a hold right after "move forward 0.2 m" re-targeted wherever the
        # drone was when the move counted as done, 7.8 cm short, so it never finished the move)
        if self._tgt is not None:                       # keep the target (and the height hold's correction)
            self._goto(*self._tgt)
        else:
            self._goto(self.x, self.y, self.z if z is None else z, self.yaw)
        end = time.time() + (seconds or 0)
        while time.time() < end:                       # in short slices so flip protection keeps running
            self._update(min(0.2, max(0.0, end - time.time())))
            self._check_upright()
            self._height_hold()
        return {"held_s": seconds or 0}

    def land(self):
        self.target_height, self._tgt = None, None
        self.set_mode("LAND")
        self._wait_disarmed(LAND_TIMEOUT_S, "landing and disarm")
        self._use_source_set(BARO_SOURCE_SET)
        return {"landed": True}

    def kill(self):
        """Emergency stop: force-disarm immediately (motors stop - the drone will fall)."""
        self._cmd(ML.MAV_CMD_COMPONENT_ARM_DISARM, 0, 21196)

    def execute(self, command):
        p = command.params
        if command.intent == "takeoff":
            return self.takeoff(p["altitude_m"])
        if command.intent == "move":
            return self.move(p["direction"], p["distance_m"])
        if command.intent == "rotate":
            return self.rotate(p["degrees"])
        if command.intent == "hold":
            return self.hold(p.get("seconds"))
        if command.intent == "land":
            return self.land()
        raise ValueError(command.intent)
