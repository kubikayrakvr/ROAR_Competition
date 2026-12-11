"""
Competition instructions:
Please do not change anything else but fill out the to-do sections.
"""

from collections import deque
from functools import reduce
import json
import os
from typing import List, Tuple, Dict, Optional
import math
import time
import numpy as np
import roar_py_interface
from LateralController import LatController
from ThrottleController import ThrottleController
from WaypointLine import WaypointLine
from SectionStats import SectionStats
import atexit

# from scipy.interpolate import interp1d

useDebug = False
useDebugPrinting = False
debugData = {}
dbg_carLocations = []
dbg_wpsToFollow = []
dbg_str = []
dbg_str2 = []
dbg_steer = []


def _steer_sections():
    """Parse ROAR_STEER_SECTION="2:1.15,6:1.10" into {2: 1.15, 6: 1.10}.

    A per-section multiplier on the steering gain, for tuning against a live
    server without editing this file between runs.  Unset in competition.
    """
    out = {}
    for part in os.environ.get("ROAR_STEER_SECTION", "").split(","):
        if ":" in part:
            k, _, v = part.partition(":")
            try:
                out[int(k.strip())] = float(v)
            except ValueError:
                pass
    return out


_STEER_SECTION = _steer_sections()

# Steering cap in section 4 and early-hairpin floor in section 9, raised from
# the 1st-place 1.45 / 1.5 to the Summer 2026 2nd-place 1.6 / 1.7
# (Shaan-Duggal/ROAR_2026_Summer_Competition).  Measured on this widened line,
# viewer on, CARLA restarted per run, interleaved (2026-12-10):
#   1.45/1.5: 13 runs, 4 crashed (lap-1 sec-4 entry drifts to ~162 km/h, then
#             a 23 deg spin in sec 3 / wall at end of sec 4); clean 319.60-319.70
#   1.6/1.7:  12 runs, 0 crashed; clean 319.60-319.65
_STEER_CAP_S4 = float(os.environ.get("ROAR_STEER_CAP_S4", "1.6"))
# Speed divisor of the global steering multiplier (speed/120).  Hammertime
# (Summer 2026 3rd) found 116 faster on their base; untested on this one.
_STEER_DIV = float(os.environ.get("ROAR_STEER_DIV", "120"))
# Slide compensation for pure pursuit (0 = off = shipped behaviour; 1 = aim
# from the direction of travel instead of the nose).  Optional section list.
_SLIP_COMP = float(os.environ.get("ROAR_SLIP_COMP", "0"))
_SLIP_COMP_SECTIONS = {int(p) for p in os.environ.get("ROAR_SLIP_COMP_SECTIONS", "").split(",") if p.strip().isdigit()}
# Speed-reference ceiling: a recorded speed-vs-position profile (npz x, y, v) of a
# known-good lap.  Where the car is faster than the profile, extra brake is
# added in proportion (never less braking than the stock planner asks for).
# Removes the one-tick brake-onset lottery that sends ~1/3 of chicane entries
# in 3.4 km/h hot.  Unset = off.
# Submitted: impulse mode on section 4 with the profile in data/ (relative
# paths resolve next to this file).
_VREF = os.environ.get("ROAR_VREF", os.path.join("data", "chB_s4_dv2.npz"))
_VREF_SECTIONS = {int(p) for p in os.environ.get("ROAR_VREF_SECTIONS", "4").split(",") if p.strip().isdigit()}
_VREF_TOL = float(os.environ.get("ROAR_VREF_TOL", "0.3"))   # km/h allowed above the profile
_VREF_K = float(os.environ.get("ROAR_VREF_K", "3.3"))       # km/h of excess per unit of brake
# replay: use the reference lap's pedals at this position (brake onset tied to
# place, not tick phase) plus two-sided speed feedback.  ceiling: brake-only cap.
_VREF_MODE = os.environ.get("ROAR_VREF_MODE", "impulse")
_VREF_LAPS = {int(p) for p in os.environ.get("ROAR_VREF_LAPS", "2,3").split(",") if p.strip().isdigit()}
# Path feedback: pure pursuit aims at a point ahead and never looks at where the
# car actually is, so a faster entry drifts wide unchecked.  Inside the zones of
# a recorded safe path (npz x, y, zone; tools/laptime/make_refpath.py) add
#   steer += KP * e + KD * de/dt     (e = metres left of the safe path; + steer = right)
# capped at CAP.  On the safe path it adds nothing.  Unset = off.
# Exit traction control: the planner only knows full throttle or none, and the
# car often accelerates out of corners at full throttle while sliding 7-10 deg,
# losing 2-5 m/s^2 to the slide.  Above TC_SLIP degrees of body slip (and above
# TC_MIN km/h, not braking) throttle is cut to TC_THR.  Unset = off.
_TC_SLIP = float(os.environ.get("ROAR_TC_SLIP", "0"))
_TC_THR = float(os.environ.get("ROAR_TC_THR", "0.7"))
_TC_MIN = float(os.environ.get("ROAR_TC_MIN", "60"))
_TC_SECTIONS = {int(p) for p in os.environ.get("ROAR_TC_SECTIONS", "").split(",") if p.strip().isdigit()}
_PFB = os.environ.get("ROAR_PATHFB", "")
_PFB_KP = float(os.environ.get("ROAR_PATHFB_KP", "0.03"))    # steer per metre
_PFB_KD = float(os.environ.get("ROAR_PATHFB_KD", "0.3"))     # steer per metre/tick
_PFB_CAP = float(os.environ.get("ROAR_PATHFB_CAP", "0.04"))
_PFB_LAPS = {int(p) for p in os.environ.get("ROAR_PATHFB_LAPS", "1,2,3").split(",") if p.strip().isdigit()}
_STEER_FLOOR_S9_EARLY = float(os.environ.get("ROAR_STEER_FLOOR_S9_EARLY", "1.7"))

# ROAR_MPC_SECTIONS="3,4": steer with the linear MPC (MpcLateral.py) in these
# sections, tracking the mean driven path.  Unset = off (MpcLateral not even
# imported).  Experimental; see tools/mpc/.
_MPC_SECTIONS = {int(p) for p in os.environ.get("ROAR_MPC_SECTIONS", "").split(",") if p.strip().isdigit()}
_MPC_CAP = float(os.environ.get("ROAR_MPC_CAP", "0.02"))   # max |trim| added to the proven steer

# ROAR_TRACE=1 (or a file path) writes a per-tick heading/slip CSV to
# debugData/.  Display only: unset in competition, and it never touches control.
_TRACE = os.environ.get("ROAR_TRACE", "").strip()

# Sections that do NOT snap their target onto the hand-built racing line and
# follow the raw waypoints instead.  Section 9 holds the hairpin - radius 20 m,
# 72 km/h, 83 ticks a lap, the slowest point on the track by a wide margin - so
# whether the line is used there is worth a measurement rather than an
# assumption.  Default "0,9" is exactly the shipped behaviour.
_NOSNAP = set()
for _p in os.environ.get("ROAR_NOSNAP", "0,9").split(","):
    if _p.strip().isdigit():
        _NOSNAP.add(int(_p))


def _int_sections(name):
    """Parse "9:20,2:30" into {9: 20, 2: 30}."""
    out = {}
    for part in os.environ.get(name, "").split(","):
        if ":" in part:
            k, _, v = part.partition(":")
            try:
                out[int(k.strip())] = int(float(v))
            except ValueError:
                pass
    return out


# The path the car actually drives is the pure-pursuit target, and two things
# set it: how far ahead it aims, and how many waypoints it averages to get
# there.  Averaging more points cuts the corner harder, which OPENS its radius
# - the one way left to raise corner speed once grip is maxed, and it needs no
# edits to the line itself.
#
# Section 9 averages 0 points, so the hairpin - radius 20 m, 83 ticks a lap,
# the slowest corner on the track - is driven completely unsmoothed.  That is
# why it did not respond to grip or to the racing line: it is geometry-bound,
# not speed-bound.  AVG_SECTION sets the count outright rather than scaling it,
# so a 0 can be lifted off the floor.
LOOKAHEAD_SCALE = float(os.environ.get("ROAR_LOOKAHEAD", 1.0))
AVG_SECTION = _int_sections("ROAR_AVG_SECTION")


def _kdd_sections():
    """ROAR_KDD_SEC="5:0.22,7:0.28": steering aim distance per km/h in the
    sections that aim by distance (3, 5, 6, 7).  Unset = the tuned defaults."""
    out = {}
    for part in os.environ.get("ROAR_KDD_SEC", "").split(","):
        bits = part.split(":")
        if len(bits) == 2:
            try:
                out[int(bits[0])] = float(bits[1])
            except ValueError:
                pass
    return out


KDD_SEC = _kdd_sections()


def _float_sections(name):
    """Parse "9:3.5,1:0.6" into {9: 3.5, 1: 0.6}."""
    out = {}
    for part in os.environ.get(name, "").split(","):
        if ":" in part:
            k, _, v = part.partition(":")
            try:
                out[int(k.strip())] = float(v)
            except ValueError:
                pass
    return out


SHIFT_SECTION = _float_sections("ROAR_SHIFT_SECTION")

# Two hand-placed brake events sit outside the speed controller entirely: one
# at waypoint 800 (section 3, the longest section at 331 ticks) and one at
# waypoint 2381 (section 9, on the approach to the hairpin).  Both are literal
# constants that were never swept - the trigger speeds decide how much straight
# is given away before each corner.  2381 fires above 257 km/h and the car's
# limiter is 257.3, so it is armed by a margin of 0.3 km/h; setting it to 999
# disables it outright.
def _widen_primary_specs():
    """Parse ROAR_WIDEN_PRIMARY="2521:2557:0.5,..." -> [(start, end, m), ...].

    Sections 0 and 9 are the only ones that never consult WaypointLine, so the
    line-widening that bought sub-320 cannot reach them - and between them they
    are 524 of a 2093-tick lap, a quarter of the race, including the hairpin at
    89 km/h.  Reaching them means shifting the raw waypoints instead.

    Note this array also feeds the throttle controller's radius lookahead for
    EVERY section, so a shift here changes corner-speed targets as well as the
    driven path.  That is coherent - the radius really did change - but it is
    why the windows must stay inside sections 0 and 9.
    """
    out = []
    for part in os.environ.get("ROAR_WIDEN_PRIMARY", "").split(","):
        bits = part.split(":")
        if len(bits) != 3:
            continue
        try:
            out.append((int(bits[0]), int(bits[1]), float(bits[2])))
        except ValueError:
            pass
    return out


def widen_waypoints(wps, specs):
    """Shift windows of a waypoint list along the local left-normal.

    Same raised-cosine profile as WaypointLine.apply_widen - zero at both ends
    of the window, peaking in the middle - so the path stays continuous.
    """
    if not specs:
        return wps
    n = len(wps)
    locs = [np.array(w.location, dtype=float) for w in wps]
    out = [np.array(l) for l in locs]
    for start, end, amount in specs:
        span = end - start
        if span < 4:
            continue
        for k in range(span + 1):
            i = (start + k) % n
            tx, ty = (locs[(i + 1) % n][0] - locs[(i - 1) % n][0],
                      locs[(i + 1) % n][1] - locs[(i - 1) % n][1])
            norm = math.hypot(tx, ty)
            if norm < 1e-6:
                continue
            nx, ny = -ty / norm, tx / norm
            w = 0.5 * (1 - math.cos(2 * math.pi * k / span))
            out[i][0] += nx * amount * w
            out[i][1] += ny * amount * w
        print(f"WIDEN_PRIMARY {start}-{end} by {amount:+.2f} m")
    return [
        roar_py_interface.RoarPyWaypoint(out[i], wps[i].roll_pitch_yaw,
                                         wps[i].lane_width)
        for i in range(n)
    ]


WIDEN_PRIMARY = _widen_primary_specs()

# The standing start is the single largest untouched block of time on the
# card: lap 1 spends 437 ticks in section 0 against 322 on a flying lap, so
# 115 ticks - 5.75 s - go to getting off the line.  The controller asks for
# full throttle from rest at tick 1, which is the one moment a tyre model will
# punish it: spinning wheels put down less force than gripping ones, so a
# capped launch can out-accelerate a maximal one.  Capping throttle for the
# first LAUNCH_TICKS ticks tests that.  Defaults are a no-op.
LAUNCH_TICKS = int(float(os.environ.get("ROAR_LAUNCH_TICKS", 0)))
LAUNCH_THR = float(os.environ.get("ROAR_LAUNCH_THR", 1.0))
# `gear = max(1, int(speed/60))` is commented "gears do not appear to have an
# impact" - never actually measured. GEAR_DIV changes that divisor.
GEAR_DIV = float(os.environ.get("ROAR_GEAR_DIV", 60.0))
# Standing start.  The runner spawns the car with automatic gears, and from
# rest the gearbox takes 31 ticks (1.55 s) to engage first gear: the car sits
# still at full throttle.  Selecting reverse for the first ticks of the race
# makes it engage a forward gear at once on release; the car never moves
# backwards and starts rolling forward ~25 ticks sooner.
START_REVERSE_TICKS = int(os.environ.get("ROAR_START_REVERSE_TICKS", 1))

S3_BRAKE_SPD = float(os.environ.get("ROAR_S3_BRAKE_SPD", 162.0))
S3_SLOW_SPD = float(os.environ.get("ROAR_S3_SLOW_SPD", 160.0))
WP2381_SPD = float(os.environ.get("ROAR_WP2381_SPD", 257.0))
# Section-2 chicane guard (see the run loop): brake this many ticks if wp 634
# is reached above this speed without the normal hard brake.
S2_GUARD_V = float(os.environ.get("ROAR_S2_GUARD_V", 178.0))
S2_GUARD_TICKS = int(os.environ.get("ROAR_S2_GUARD_TICKS", 3))
# Section-1 late-bite fix (see the run loop): extra full-brake ticks added at
# the first chicane when the brakes took effect a tick late.  0 = off.
S1_LATE_TICKS = int(os.environ.get("ROAR_S1_LATE_TICKS", 1))
S1_LATE_DV = float(os.environ.get("ROAR_S1_LATE_DV", -0.5))
# Test switch: drop the first commanded hard-brake tick at the first chicane
# (throttle stays on), which reproduces a late bite.  Off in competition.
S1_TEST_LATE = os.environ.get("ROAR_S1_TEST_LATE", "0") == "1"


def dist_to_waypoint(location, waypoint: roar_py_interface.RoarPyWaypoint):
    return np.linalg.norm(location[:2] - waypoint.location[:2])


def filter_waypoints(
    location: np.ndarray,
    current_idx: int,
    waypoints: List[roar_py_interface.RoarPyWaypoint],
) -> int:
    for i in range(current_idx, len(waypoints) + current_idx):
        if dist_to_waypoint(location, waypoints[i % len(waypoints)]) < 3:
            return i % len(waypoints)
    min_dist = 1000
    min_ind = current_idx
    for i in range(0, 20):
        ind = (current_idx + i) % len(waypoints)
        d = dist_to_waypoint(location, waypoints[ind])
        if d < min_dist:
            min_dist = d
            min_ind = ind
    return min_ind


def findClosestIndex(location, waypoints: List[roar_py_interface.RoarPyWaypoint]):
    lowestDist = 100
    closestInd = 0
    for i in range(0, len(waypoints)):
        dist = dist_to_waypoint(location, waypoints[i % len(waypoints)])
        if dist < lowestDist:
            lowestDist = dist
            closestInd = i
    return closestInd % len(waypoints)


_SOLUTION = None


@atexit.register
def printRaceSummary():
    """Final scoreboard, printed even if the run is interrupted."""
    s = _SOLUTION
    if s is None or not getattr(s, "num_ticks", 0):
        return
    total = s.num_ticks * 0.05
    print("RACE  " + "=" * 58)
    print(f"RACE  FINAL: {total:.2f} s   top speed {s.best_speed:.1f} km/h")
    for i, t in enumerate(s.lap_times, 1):
        print(f"RACE    lap {i}: {t:7.2f} s")
    if len(s.lap_times) < 3:
        # The final lap ends when the runner stops, so it never triggers the
        # section-0 crossing that banners the other laps - derive it instead.
        part = total - sum(s.lap_times)
        print(f"RACE    lap {len(s.lap_times)+1}: {part:7.2f} s (final lap)")
    print("RACE    reference 321.70 s  |  this code as given 321.25 s")
    print("RACE  " + "=" * 58)


@atexit.register
def saveDebugData():
    print("Saving...")
    dbg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debugData")
    fname = os.path.join(dbg_dir, "line.txt")
    # A fresh checkout has no debugData/, and this runs at exit - so without
    # the makedirs the run ENDS on a FileNotFoundError traceback even though
    # the race itself completed cleanly. Harmless to the result, alarming to
    # anyone reading the output.
    os.makedirs(dbg_dir, exist_ok=True)
    with open(fname, "w+") as outfile:
        outfile.write("\n--- Debug steer\n")
        for line in dbg_steer:
            outfile.write(f"{line}\n")
        outfile.write("\n--- Locatons\n")
        for line in dbg_carLocations:
            outfile.write(f"{line}\n")
        outfile.write("\n--- wpsToFollow\n")
        for line in dbg_wpsToFollow:
            outfile.write(f"{line}\n")
        outfile.write("\n--- Debug str\n")
        for line in dbg_str2:
            outfile.write(f"{line}\n")
        outfile.write("\n--- More Debug str\n")
        for line in dbg_str:
            outfile.write(f"{line}\n")
    print(f"Saved. {fname}")

    if useDebug:
        print("Saving debug data")
        jsonData = json.dumps(debugData, indent=4)
        with open(os.path.join(dbg_dir, "debugData.json"), "w+") as outfile:
            outfile.write(jsonData)
        print("Debug Data Saved")


RESPAWN_JUMP_THRESHOLD_M = 20.0  # top speed is ~3.6 m/tick, so only a teleport trips this


def section_for_waypoint_index(index, section_indeces, wp_count):
    n = len(section_indeces)
    index %= wp_count
    for i, start in enumerate(section_indeces):
        span = (section_indeces[(i + 1) % n] - start) % wp_count
        if (index - start) % wp_count < span:
            return i
    return 0


class RoarCompetitionSolution:
    def __init__(
        self,
        maneuverable_waypoints: List[roar_py_interface.RoarPyWaypoint],
        vehicle: roar_py_interface.RoarPyActor,
        camera_sensor: roar_py_interface.RoarPyCameraSensor = None,
        location_sensor: roar_py_interface.RoarPyLocationInWorldSensor = None,
        velocity_sensor: roar_py_interface.RoarPyVelocimeterSensor = None,
        rpy_sensor: roar_py_interface.RoarPyRollPitchYawSensor = None,
        occupancy_map_sensor: roar_py_interface.RoarPyOccupancyMapSensor = None,
        collision_sensor: roar_py_interface.RoarPyCollisionSensor = None,
    ) -> None:
        self.maneuverable_waypoints = maneuverable_waypoints
        self.vehicle = vehicle
        self.camera_sensor = camera_sensor
        self.location_sensor = location_sensor
        self.velocity_sensor = velocity_sensor
        self.rpy_sensor = rpy_sensor
        self.occupancy_map_sensor = occupancy_map_sensor
        self.collision_sensor = collision_sensor
        self.lat_controller = LatController()
        self.throttle_controller = ThrottleController()
        self.section_stats = None
        self.section_indeces = []
        self.num_ticks = 0
        self.current_section = 0
        self.lapNum = 1
        self.previous_waypoint_to_follow = None
        self.max_radius = 10000
        self.previous_location = None
        self.total_dist = 0
        self.waypoint_line = WaypointLine()
        self.previous_brake = False
        self.s3_mult = 1
        self.respawn_resync_location = None
        self.respawn_count = 0
        self._trace_file = None
        self._trace_prev_yaw = None
        self._vref = None
        self._vref_i = 0
        self._vref_rel = None
        self._vref_done = set()
        self._vref_imp_left = 0
        self._pfb = None
        self._pfb_i = 0
        self._pfb_prev = None
        self._pfb_stat = None
        if _PFB:
            p = _PFB if os.path.isabs(_PFB) else os.path.join(os.path.dirname(os.path.abspath(__file__)), _PFB)
            z = np.load(p)
            self._pfb = (z["x"].astype(float), z["y"].astype(float))
            print(f"PATHFB {os.path.basename(p)}: {len(z['x'])} pts, kp {_PFB_KP} kd {_PFB_KD} cap {_PFB_CAP}")
        if _VREF:
            p = _VREF if os.path.isabs(_VREF) else os.path.join(os.path.dirname(os.path.abspath(__file__)), _VREF)
            z = np.load(p)
            self._vref = (z["x"].astype(float), z["y"].astype(float), z["v"].astype(float))
            self._vref_ped = (z["thr"].astype(float), z["brk"].astype(float)) if "thr" in z.files else None
            self._vref_zone = z["zone"].astype(int) if "zone" in z.files else np.zeros(len(z["v"]), dtype=int)
            print(f"VREF {os.path.basename(p)}: {len(z['v'])} pts, sections {sorted(_VREF_SECTIONS)}, "
                  f"tol {_VREF_TOL} gain {_VREF_K}")
        self.mpc = None
        self._mpc_prev_yaw = None
        self._mpc_active = False
        self.mpc_ticks = 0
        if _MPC_SECTIONS:
            from MpcLateral import MpcLateral
            self.mpc = MpcLateral(os.path.join(os.path.dirname(__file__), "mpc_data"))
            print(f"RACE  MPC steering trim (cap {_MPC_CAP}) in sections {sorted(_MPC_SECTIONS)}")
        # --- live lap timer (display only; no effect on control) ------------
        # The runner prints a line every tick, so pipe its stdout through
        # `Select-String "RACE"` to watch just this.  0.05 s per tick is the
        # runner's fixed control step, and it is simulated time, so these
        # figures match the official result exactly.
        self.lap_times = []
        self.lap_start_tick = 0
        self.best_speed = 0.0
        self._last_report_tick = 0
        global _SOLUTION
        _SOLUTION = self

    async def initialize(self) -> None:
        # NOTE waypoints are changed through this line
        self.maneuverable_waypoints = (
            roar_py_interface.RoarPyWaypoint.load_waypoint_list(
                np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "waypoints", "waypointsPrimary.npz"))
            )[35:]
        )
        self.maneuverable_waypoints = widen_waypoints(
            self.maneuverable_waypoints, WIDEN_PRIMARY)
        self.section_stats = SectionStats(
            self.maneuverable_waypoints, self.location_sensor, self.velocity_sensor)

        sectionLocations = [
            [-278, 372], # Section 0 start location
            [64, 890], # Section 1 start location
            [511, 1037], # Section 2 start location
            [762, 908], # Section 3 start location
            [198, 307], # Section 4 start location
            [-11, 60], # Section 5 start location
            [-85, -339], # Section 6 start location
            [-210, -1060], # Section 7 start location 
            [-318, -991], # Section 8 start location
            [-352, -119], # Section 9 start location
        ]
        # for i in sectionLocations:
        #     self.section_indeces.append(
        #         findClosestIndex(i, self.maneuverable_waypoints)
        #     )
        self.section_indeces = [2611, 322, 557, 739, 1158, 1317, 1516, 1881, 1944, 2359]

        print(f"True total length: {len(self.maneuverable_waypoints) * 3}")
        print(f"1 lap length: {len(self.maneuverable_waypoints)}")
        print(f"Section indexes: {self.section_indeces}")
        print("\nLap 1\n")

        # Receive location, rotation and velocity data
        vehicle_location = self.location_sensor.get_last_gym_observation()
        vehicle_rotation = self.rpy_sensor.get_last_gym_observation()
        vehicle_velocity = self.velocity_sensor.get_last_gym_observation()

        self.current_waypoint_idx = 0
        self.current_waypoint_idx = filter_waypoints(
            vehicle_location, self.current_waypoint_idx, self.maneuverable_waypoints
        )
        self.previous_location = vehicle_location


    def _maybe_resync_after_respawn(self, vehicle_location) -> bool:
        """Recover after the runner's respawn() teleports the car to the start.

        Never fires on a clean run (no >20 m jump between ticks).  On a respawn
        it re-derives the section, re-finds the racing line with a full search
        and clears throttle-controller history.  Ported from the Summer 2026
        2nd-place solution (Shaan-Duggal/ROAR_2026_Summer_Competition).
        """
        prev = self.respawn_resync_location
        self.respawn_resync_location = vehicle_location
        if prev is None:
            return False
        if math.hypot(vehicle_location[0] - prev[0],
                      vehicle_location[1] - prev[1]) < RESPAWN_JUMP_THRESHOLD_M:
            return False

        # filter_waypoints cannot be trusted here: the spawn point lies in the
        # 35 waypoints dropped by [35:], so nothing is within its 3 m radius and
        # it falls back to the stale pre-crash index (seen live: resynced to
        # section 4 instead of 0).  Use a full nearest-waypoint search.
        self.current_waypoint_idx = findClosestIndex(
            vehicle_location, self.maneuverable_waypoints)
        self.current_section = section_for_waypoint_index(
            self.current_waypoint_idx, self.section_indeces,
            len(self.maneuverable_waypoints))
        self.waypoint_line.resync_to_location(vehicle_location)
        self.throttle_controller.reset_after_teleport(vehicle_location)
        if self.mpc is not None:
            self.mpc.reset()
        self.previous_brake = False
        self.s3_mult = 1
        self.lapNum = 1  # runner wipes lap progress on respawn
        self.lap_start_tick = self.num_ticks
        self.respawn_count += 1
        print(f"RACE  !!! respawn #{self.respawn_count} detected at tick "
              f"{self.num_ticks}: resynced to wp {self.current_waypoint_idx}, "
              f"section {self.current_section}, "
              f"line idx {self.waypoint_line.prev_index}")
        return True

    async def step(self) -> None:
        """
        This function is called every world step.
        Note: You should not call receive_observation() on any sensor here, instead use get_last_observation() to get the last received observation.
        You can do whatever you want here, including apply_action() to the vehicle.
        """
        self.num_ticks += 1
        self.section_stats.step()

        # Receive location, rotation and velocity data
        vehicle_location = self.location_sensor.get_last_gym_observation()
        vehicle_rotation = self.rpy_sensor.get_last_gym_observation()
        vehicle_velocity = self.velocity_sensor.get_last_gym_observation()
        vehicle_velocity_norm = np.linalg.norm(vehicle_velocity)
        current_speed_kmh = vehicle_velocity_norm * 3.6

        # Find the waypoint closest to the vehicle
        self.current_waypoint_idx = filter_waypoints(
            vehicle_location, self.current_waypoint_idx, self.maneuverable_waypoints
        )

        self._maybe_resync_after_respawn(vehicle_location)

        for i, section_ind in enumerate(self.section_indeces):
            if (
                abs(self.current_waypoint_idx - section_ind) <= 2
                and i != self.current_section
            ):
                self.current_section = i
                if self.current_section == 0 and self.lapNum != 3:
                    self.lapNum += 1
                    lap_s = (self.num_ticks - self.lap_start_tick) * 0.05
                    self.lap_times.append(lap_s)
                    self.lap_start_tick = self.num_ticks
                    print(f"RACE  >>> LAP {len(self.lap_times)} COMPLETE: "
                          f"{lap_s:7.2f} s   (total {self.num_ticks*0.05:7.2f} s)"
                          f"   top speed {self.best_speed:.1f} km/h")

        # --- live timer readout (display only) ---
        self.best_speed = max(self.best_speed, current_speed_kmh)
        if self.num_ticks - self._last_report_tick >= 20:      # once a second
            self._last_report_tick = self.num_ticks
            total = self.num_ticks * 0.05
            lap_t = (self.num_ticks - self.lap_start_tick) * 0.05
            bar = "#" * int(current_speed_kmh / 10)
            print(f"RACE  lap {self.lapNum}  {lap_t:6.2f}s | total {total:7.2f}s"
                  f" | sec {self.current_section} | {current_speed_kmh:6.1f} km/h "
                  f"{bar}")

        nextWaypointIndex = self.get_lookahead_index(current_speed_kmh)
        waypoint_to_follow = self.next_waypoint_smooth(current_speed_kmh, vehicle_location)
        waypoint_to_follow_location = waypoint_to_follow.location
        snap_to_line_location = self.waypoint_line.get_next_waypoint_location(waypoint_to_follow.location)
        if self.current_section not in _NOSNAP:
            waypoint_to_follow_location = snap_to_line_location

        # Pure pursuit controller to steer the vehicle.  Optional slide
        # compensation: aim from a heading blended toward the direction of
        # travel, so a car sliding 15-20 deg is not mistaken for one already
        # turning that hard (which makes pure pursuit under-steer and run wide).
        pp_rotation = vehicle_rotation
        if _SLIP_COMP != 0.0 and current_speed_kmh > 20 and (
                not _SLIP_COMP_SECTIONS or self.current_section in _SLIP_COMP_SECTIONS):
            course = math.atan2(float(vehicle_velocity[1]), float(vehicle_velocity[0]))
            slip = (float(vehicle_rotation[2]) - course + math.pi) % (2 * math.pi) - math.pi
            pp_rotation = np.array(vehicle_rotation, dtype=float).copy()
            pp_rotation[2] = float(vehicle_rotation[2]) - _SLIP_COMP * slip
        steer_control, steer_debug = self.lat_controller.run(
            vehicle_location, pp_rotation, waypoint_to_follow_location, self.current_waypoint_idx
        )

        # Custom controller to control the vehicle's speed
        waypoints_for_throttle = (self.maneuverable_waypoints * 2)[
            nextWaypointIndex : nextWaypointIndex + 300
        ]
        num_points_before_lookahead = 9
        wp_len = len(self.maneuverable_waypoints)
        wp_ind_for_throttle = ((nextWaypointIndex + wp_len) - num_points_before_lookahead) % wp_len
        additional_waypoints = (self.maneuverable_waypoints * 2)[
            wp_ind_for_throttle : wp_ind_for_throttle + 300
        ]
        self.throttle_controller.lap = self.lapNum
        throttle, brake, gear, speed_data, throttle_debug_str = self.throttle_controller.run(
            waypoints_for_throttle,
            vehicle_location,
            current_speed_kmh,
            self.current_section,
            additional_waypoints,
        )

        steerMultiplier = round((current_speed_kmh + 0.001) / _STEER_DIV, 3)
        # Per-section steering-authority trim, applied at the very end so it
        # composes with the hand-tuned ladder below.  Sections 2 and 6 refuse
        # any extra corner speed - if that is because the car runs wide rather
        # than because it runs out of grip, more steer there should unlock it.
        # Unset in competition (see _STEER_SECTION), so a no-op there.
        
        if self.current_waypoint_idx in [800, 801]:
            self.s3_mult = 0.85
            if current_speed_kmh >= S3_BRAKE_SPD:
                self.s3_mult = 0.95
                if not self.previous_brake:
                    throttle = 0
                    brake = 1
                    self.previous_brake = True
            if current_speed_kmh < S3_SLOW_SPD:
                self.s3_mult = 0.75
            print(f"spd {current_speed_kmh} mult{self.s3_mult} sec={self.current_section}")
        if self.current_waypoint_idx in [802, 803, 804]:
            self.previous_brake = False

        if (self._vref is not None and self.current_section in _VREF_SECTIONS
                and self.lapNum in _VREF_LAPS and self.respawn_count == 0):
            throttle, brake = self._vref_limit(vehicle_location, current_speed_kmh, throttle, brake)

        if self.current_section == 2:
            steerMultiplier *= 1.2
        if self.current_section in [3]:
            if self.current_waypoint_idx < 813:
                steerMultiplier *= self.s3_mult
            elif self.current_waypoint_idx < 845:
                steerMultiplier *= 1.45
            else:
                steerMultiplier *= 1
                self.s3_mult = 1

        if self.current_section == 4:
            steerMultiplier = min(_STEER_CAP_S4, steerMultiplier * 1.65)
        if self.current_section == 5:
            steerMultiplier *= 1.1
        if self.current_section in [6]:
            steerMultiplier = np.clip(steerMultiplier * 3.2, 3.1, 7)
        if self.current_section == 7:
            steerMultiplier *= 1.75

        if self.current_section == 9:
            if self.current_waypoint_idx > 2580:
                steerMultiplier = max(steerMultiplier, 1.7)
            else:
                steerMultiplier = max(steerMultiplier, _STEER_FLOOR_S9_EARLY)

        if self.current_section in _STEER_SECTION:
            steerMultiplier *= _STEER_SECTION[self.current_section]

        steer_value = np.clip(steer_control * steerMultiplier, -1, 1)
        # sec3
        if  820 < self.current_waypoint_idx < 837:
            steer_value = np.clip(steer_control * steerMultiplier, -0.007, 1)

        if self._pfb is not None and self.lapNum in _PFB_LAPS and self.respawn_count == 0:
            steer_value = self._path_feedback(vehicle_location, steer_value)

        self._mpc_active = False
        if self.mpc is not None:
            # MPC trim: the proven steer keeps driving; MPC adds a capped correction.
            self.mpc.set_lap(self.lapNum)
            self.mpc.track(float(vehicle_location[0]), float(vehicle_location[1]),
                           float(vehicle_rotation[2]), float(vehicle_velocity[0]),
                           float(vehicle_velocity[1]), current_speed_kmh,
                           float(np.clip(brake, 0, 1)))
            delta = None
            if self.current_section in _MPC_SECTIONS:
                delta = self.mpc.solve(float(steer_value), _MPC_CAP)
            if delta is not None:
                steer_value = float(np.clip(steer_value + delta, -1, 1))
                self._mpc_active = True
                self.mpc_ticks += 1
            self.mpc.note_delta(delta if delta is not None else 0.0)
            self.mpc.note_applied(float(steer_value))
        if self.current_waypoint_idx in [2381, 2382] and current_speed_kmh > WP2381_SPD:
            if not self.previous_brake:
              throttle = 0
              brake = 1
              self.previous_brake = True
        if self.current_waypoint_idx in [2383, 2384, 2385]:
            self.previous_brake = False

        # Section-2 chicane guard.  Every normal lap brakes hard for 2-4 ticks
        # around waypoint 627 and reaches wp 640 at <= 176 km/h.  A lap that
        # comes off section 1 a little slow can miss that brake altogether
        # (only the light 0.6 phase fires), reaches wp 640 at 181-183 km/h and
        # hits the chicane fence (both chicane crashes seen in testing).  If wp
        # 634 is reached with no hard brake since wp 615, brake as a normal lap
        # would.  Never fires on a normal lap; a forced missed brake crashed 4/4
        # without it and was rescued 24/24 laps with it.
        # Section-1 late-bite fix.  The first chicane brakes from ~246 km/h
        # (239 on lap 1) at wp ~390.  On a normal lap the car has lost >= 1.0
        # km/h three ticks after the first hard-brake command; about 1 lap in
        # 400 the brakes bite a tick late and it is still at +0.2..+0.3.  The
        # controller then releases on its usual tick ~4 km/h too fast, the car
        # slides to ~28 deg slip and leaves section 1 slow (+1 s, and the
        # setup for the section-2 chicane crash).  Make up the lost tick: hold
        # full brake for S1_LATE_TICKS more ticks when the controller releases.
        if self.current_section == 1 and (S1_LATE_TICKS > 0 or S1_TEST_LATE):
            w = self.current_waypoint_idx
            if w < 370:
                self._s1_on = None
                self._s1_late = False
                self._s1_extra = 0
                self._s1_dropped = False
            elif w <= 430:
                on = getattr(self, "_s1_on", None)
                if on is None and brake >= 0.99 and current_speed_kmh > 230:
                    self._s1_on = on = (self.num_ticks, current_speed_kmh)
                    if S1_TEST_LATE and not getattr(self, "_s1_dropped", False):
                        self._s1_dropped = True
                        throttle, brake = 1, 0
                        print(f"S1 TEST dropped brake at wp {w}")
                if on is not None and self.num_ticks == on[0] + 3:
                    dv = current_speed_kmh - on[1]
                    self._s1_late = dv > S1_LATE_DV
                    if self._s1_late:
                        print(f"S1 LATE bite: dv3 {dv:+.2f} km/h at wp {w}")
                ne = getattr(self, "_s1_extra", 0)
                if (getattr(self, "_s1_late", False) and on is not None
                        and self.num_ticks > on[0] + 3 and brake < 0.99 and ne < S1_LATE_TICKS):
                    throttle, brake = 0, 1
                    self._s1_extra = ne + 1
                    print(f"S1 LATE extra brake {ne + 1} at wp {w} {current_speed_kmh:.1f} km/h")

        if self.current_section == 2:
            w = self.current_waypoint_idx
            if w < 615:
                self._s2_hard = False
                self._s2_force = 0
            elif w <= 645:
                if brake >= 0.99:
                    self._s2_hard = True
                nf = getattr(self, "_s2_force", 0)
                if (not getattr(self, "_s2_hard", False) and w >= 634 and nf < S2_GUARD_TICKS
                        and (nf > 0 or current_speed_kmh > S2_GUARD_V)):
                    throttle, brake = 0, 1
                    self._s2_force = nf + 1
                    print(f"S2 GUARD brake {nf + 1} at wp {w} {current_speed_kmh:.1f} km/h")

        if LAUNCH_TICKS and self.num_ticks <= LAUNCH_TICKS:
            throttle = min(throttle, LAUNCH_THR)

        if (_TC_SLIP > 0 and current_speed_kmh > _TC_MIN and brake <= 0.0 and throttle > _TC_THR
                and (not _TC_SECTIONS or self.current_section in _TC_SECTIONS)):
            course = math.atan2(float(vehicle_velocity[1]), float(vehicle_velocity[0]))
            slip = math.degrees((float(vehicle_rotation[2]) - course + math.pi) % (2 * math.pi) - math.pi)
            if abs(slip) > _TC_SLIP:
                throttle = _TC_THR

        control = {
            "throttle": np.clip(throttle, 0, 1),
            "steer": steer_value,
            "brake": np.clip(brake, 0, 1),
            "hand_brake": 0,
            "reverse": 1 if self.num_ticks <= START_REVERSE_TICKS else 0,
            "target_gear": gear,  # Gears do not appear to have an impact on speed
        }
        
        if useDebug:
            dbg_carLocations.append(f"{vehicle_location[0]}, {vehicle_location[1]}")
            dbg_wpsToFollow.append(f"{waypoint_to_follow_location[0]}, {waypoint_to_follow_location[1]}")

            self.total_dist += np.linalg.norm(vehicle_location - self.previous_location)
            self.previous_location = vehicle_location
            s = f"{self.total_dist:.0f}, {current_speed_kmh:.0f}, {speed_data.recommended_speed_now:.0f}, {speed_data.name}, {brake*10:.2f}"
            dbg_str.append(s)
            wp_ind = (self.lapNum-1)*3000 + self.current_waypoint_idx
            s = f"{wp_ind:.0f}, {current_speed_kmh:.0f}, {speed_data.recommended_speed_now:.0f}, {speed_data.name}, {brake*10:.2f}"
            dbg_steer.append(s)

            wpl = waypoint_to_follow_location
            d = np.linalg.norm(waypoint_to_follow.location - vehicle_location)
            s = f"d {self.total_dist:.0f} t {self.num_ticks} ind {self.current_waypoint_idx} \
sp {current_speed_kmh:.2f} rec {speed_data.recommended_speed_now:.1f} dif {(current_speed_kmh - speed_data.recommended_speed_now):.1f} \
r={speed_data.r:.0f}: {throttle_debug_str}, \
t {control['throttle']:.3f} \
br {control['brake']:.3f} \
st: {control['steer']:.10f}, \
{steer_control:.6f}, {steerMultiplier:.6f} trgt wp:ind {nextWaypointIndex} {nextWaypointIndex - self.current_waypoint_idx} {d:.1f} \
loc: ({vehicle_location[0]:.2f}, {vehicle_location[1]:.2f}) wp({wpl[0]:.1f}, {wpl[1]:.1f}) {steer_debug} section {self.current_section}"
            dbg_str2.append(s)


        if useDebug:
            debugData[self.num_ticks] = {}
            debugData[self.num_ticks]["loc"] = [
                round(vehicle_location[0].item(), 3),
                round(vehicle_location[1].item(), 3),
            ]
            debugData[self.num_ticks]["throttle"] = round(float(control["throttle"]), 3)
            debugData[self.num_ticks]["brake"] = round(float(control["brake"]), 3)
            debugData[self.num_ticks]["steer"] = round(float(control["steer"]), 10)
            debugData[self.num_ticks]["speed"] = round(current_speed_kmh, 3)
            debugData[self.num_ticks]["lap"] = self.lapNum

#             if useDebugPrinting and self.num_ticks % 5 == 0:
#                 print(
#                     f"- Target waypoint: ({waypoint_to_follow.location[0]:.2f}, {waypoint_to_follow.location[1]:.2f}) index {nextWaypointIndex} \n\
# Current location: ({vehicle_location[0]:.2f}, {vehicle_location[1]:.2f}) index {self.current_waypoint_idx} section {self.current_section} \n\
# Distance to target waypoint: {math.sqrt((waypoint_to_follow.location[0] - vehicle_location[0]) ** 2 + (waypoint_to_follow.location[1] - vehicle_location[1]) ** 2):.3f}\n"
#                 )

#                 print(
#                     f"--- Speed: {current_speed_kmh:.2f} kph \n\
# Throttle: {control['throttle']:.3f} \n\
# Brake: {control['brake']:.3f} \n\
# Steer: {control['steer']:.10f} \n"
#                 )

        if _TRACE:
            self._write_trace(vehicle_location, vehicle_rotation, vehicle_velocity,
                              current_speed_kmh, control)

        await self.vehicle.apply_action(control)
        return control

    def _write_trace(self, loc, rpy, vel, speed_kmh, control) -> None:
        """Per-tick heading/slip trace (ROAR_TRACE only; never alters control).

        slip = heading the car points (yaw) minus the direction it is actually
        travelling (atan2 of velocity).  0 = tracking cleanly; large = sliding.
        """
        if self._trace_file is None:
            path = _TRACE
            if path in ("1", "true", "yes"):
                path = os.path.join(os.path.dirname(__file__), "debugData",
                                    time.strftime("trace_%Y%m%d_%H%M%S.csv"))
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self._trace_file = open(path, "w", buffering=1 << 16)
            atexit.register(self._trace_file.close)
            self._trace_file.write("tick,lap,section,wp,x,y,speed_kmh,yaw_deg,course_deg,"
                                   "slip_deg,yaw_rate_dps,steer,throttle,brake,respawns,mpc\n")
            print(f"RACE  trace -> {path}")
        yaw = math.degrees(float(rpy[2]))
        if speed_kmh > 5.0:
            course = math.degrees(math.atan2(float(vel[1]), float(vel[0])))
            slip = (yaw - course + 180.0) % 360.0 - 180.0
        else:
            course, slip = float("nan"), 0.0
        yaw_rate = 0.0 if self._trace_prev_yaw is None else \
            ((yaw - self._trace_prev_yaw + 180.0) % 360.0 - 180.0) / 0.05
        self._trace_prev_yaw = yaw
        self._trace_file.write(
            f"{self.num_ticks},{self.lapNum},{self.current_section},{self.current_waypoint_idx},"
            f"{float(loc[0]):.2f},{float(loc[1]):.2f},{speed_kmh:.1f},{yaw:.2f},{course:.2f},"
            f"{slip:.2f},{yaw_rate:.1f},{float(control['steer']):.4f},"
            f"{float(control['throttle']):.3f},{float(control['brake']):.3f},{self.respawn_count},"
            f"{int(self._mpc_active)}\n")
        if self.num_ticks % 20 == 0:
            self._trace_file.flush()  # keep path data if the race is hard-killed

    def _path_feedback(self, loc, steer):
        """Steer back toward the recorded safe path inside its zones (see _PFB)."""
        X, Y = self._pfb
        n = len(X)
        px, py = float(loc[0]), float(loc[1])
        lo, hi = max(0, self._pfb_i - 5), min(n, self._pfb_i + 40)
        d2 = (X[lo:hi] - px) ** 2 + (Y[lo:hi] - py) ** 2
        if len(d2) == 0 or d2.min() > 16.0:
            lo, hi = 0, n
            d2 = (X - px) ** 2 + (Y - py) ** 2
        j = lo + int(np.argmin(d2))
        if d2.min() > 16.0 or j == 0 or j >= n - 1:   # outside the zones
            if self._pfb_stat is not None:
                emax, dmax, k = self._pfb_stat
                print(f"PATHFB lap {self.lapNum}: max |e| {emax:.2f} m, max |delta| {dmax:.3f}, {k} ticks")
                self._pfb_stat = None
            self._pfb_prev = None
            return steer
        self._pfb_i = j
        tx, ty = X[j + 1] - X[j - 1], Y[j + 1] - Y[j - 1]
        tn = math.hypot(tx, ty)
        if tn < 1e-6:
            return steer
        e = ((px - X[j]) * -ty + (py - Y[j]) * tx) / tn     # metres left of the safe path
        de = 0.0 if self._pfb_prev is None else e - self._pfb_prev
        self._pfb_prev = e
        delta = max(-_PFB_CAP, min(_PFB_CAP, _PFB_KP * e + _PFB_KD * de))
        delta *= min(1.0, j / 20.0, (n - 1 - j) / 20.0)     # fade in/out at the zone ends: no steering jolt
        emax, dmax, k = self._pfb_stat or (0.0, 0.0, 0)
        self._pfb_stat = (max(emax, abs(e)), max(dmax, abs(delta)), k + 1)
        return float(np.clip(steer + delta, -1, 1))

    def _vref_limit(self, loc, speed_kmh, throttle, brake):
        """Brake down to the reference profile where the car is above it (see _VREF)."""
        X, Y, V = self._vref
        n = len(V)
        px, py = float(loc[0]), float(loc[1])
        lo, hi = max(0, self._vref_i - 3), min(n, self._vref_i + 30)
        d2 = (X[lo:hi] - px) ** 2 + (Y[lo:hi] - py) ** 2
        if len(d2) == 0 or d2.min() > 25.0:          # lost: full search
            lo, hi = 0, n
            d2 = (X - px) ** 2 + (Y - py) ** 2
        j = lo + int(np.argmin(d2))
        if d2.min() > 25.0:                          # not on the profile's stretch of road
            return throttle, brake
        self._vref_i = j
        # interpolate along the segment that contains the projection
        if j + 1 < n:
            ax, ay = X[j + 1] - X[j], Y[j + 1] - Y[j]
            L2 = ax * ax + ay * ay
            t = ((px - X[j]) * ax + (py - Y[j]) * ay) / L2 if L2 > 1e-9 else 0.0
            if t < 0 and j > 0:
                j -= 1
                ax, ay = X[j + 1] - X[j], Y[j + 1] - Y[j]
                L2 = ax * ax + ay * ay
                t = ((px - X[j]) * ax + (py - Y[j]) * ay) / L2 if L2 > 1e-9 else 0.0
            t = min(1.0, max(0.0, t))
            vref = V[j] + t * (V[j + 1] - V[j])
        else:
            t = 0.0
            vref = V[j]
        if _VREF_MODE == "impulse" and self._vref_ped is not None:
            # One-off correction at the end of the reference's first brake block.
            # The car answers a brake tick ~8 ticks later, so per-tick feedback
            # winds up; instead add whole brake ticks once: one full tick of brake
            # lowers the later speed by ~3.4 km/h (fitted, tools/laptime/brake_model.py).
            # The profile may hold several corners (zone id per point); each zone's
            # first brake release gets its own one-off check per lap.
            if self._vref_rel is None:
                b = self._vref_ped[1]
                zone = self._vref_zone
                self._vref_rel = {}
                for i in range(1, n):
                    if zone[i] == zone[i - 1] and b[i - 1] > 0.5 and b[i] < 0.5 \
                            and zone[i] not in self._vref_rel:
                        self._vref_rel[zone[i]] = i
            zj = self._vref_zone[j]
            rel = self._vref_rel.get(zj, -1)
            if rel >= 0 and j >= rel and (self.lapNum, zj) not in self._vref_done:
                self._vref_done.add((self.lapNum, zj))
                err = speed_kmh - vref
                self._vref_imp_left = int(min(2, max(0, round(err / _VREF_K))))
                print(f"VREF lap {self.lapNum} zone {zj}: release err {err:+.1f} km/h -> "
                      f"{self._vref_imp_left} extra brake tick(s)")
            if self._vref_imp_left > 0:
                self._vref_imp_left -= 1
                return 0.0, 1.0
            return throttle, brake
        if _VREF_MODE == "replay" and self._vref_ped is not None:
            # last reference sample at or behind the car: its pedals were held for that tick
            k = j if t < 1.0 else min(j + 1, n - 1)
            thr, brk = float(self._vref_ped[0][k]), float(self._vref_ped[1][k])
            err = speed_kmh - vref
            if err > _VREF_TOL:                       # hot: add brake
                brk = min(1.0, brk + (err - _VREF_TOL) / _VREF_K)
                thr = 0.0 if brk > 0.5 else thr
            elif err < -_VREF_TOL and brk > 0:        # slow: ease off the brake
                brk = max(0.0, brk + (err + _VREF_TOL) / _VREF_K)
                if brk == 0.0:
                    thr = 1.0
            return thr, brk
        excess = speed_kmh - vref - _VREF_TOL
        if excess > 0:
            b = min(1.0, excess / _VREF_K)
            if b > brake:
                return 0.0, b
        return throttle, brake

    def get_lookahead_value(self, speed):
        """
        Returns the number of waypoints to look ahead based on the speed the car is currently going
        """
        speed_to_lookahead_dict = {
            90: 9,
            110: 11,
            130: 14,
            160: 18,
            180: 22,
            200: 26,
            250: 30,
            300: 35,
        }

        # Interpolation method
        # NOTE does not work as well as the dictionary lookahead method, likely to cause crashes.

        # speedBoundList = [0, 90, 110, 130, 160, 180, 200, 250, 300]
        # lookaheadList = [5, 11, 13, 15, 18, 22, 25, 28, 32]

        # interpolationFunction = interp1d(speedBoundList, lookaheadList)
        # return int(interpolationFunction(speed))

        for speed_upper_bound, num_points in speed_to_lookahead_dict.items():
            if speed < speed_upper_bound:
                return max(1, int(round(num_points * LOOKAHEAD_SCALE)))
        return max(1, int(round(8 * LOOKAHEAD_SCALE)))

    def get_lookahead_index(self, speed):
        """
        Adds the lookahead waypoint to the current waypoint and normalizes it so that the value does not go out of bounds
        """
        num_waypoints = self.get_lookahead_value(speed)
        # print("speed " + str(speed)
        #       + " cur_ind " + str(self.current_waypoint_idx)
        #       + " num_points " + str(num_waypoints)
        #       + " index " + str((self.current_waypoint_idx + num_waypoints) % len(self.maneuverable_waypoints)) )
        return (self.current_waypoint_idx + num_waypoints) % len(
            self.maneuverable_waypoints
        )

    # def get_lateral_pid_config(self):
    #     """
    #     Returns the PID values for the lateral (steering) PID
    #     """
    #     with open(
    #         f"{os.path.dirname(__file__)}\\configs\\LatPIDConfig.json", "r"
    #     ) as file:
    #         config = json.load(file)
    #     return config

    # The idea and code for averaging points is from smooth_waypoint_following_local_planner.py (Summer 2023)
    def next_waypoint_smooth(self, current_speed: float, vehicle_location: float):
        """
        If the speed is higher than 70, 'smooth out' the path that the car will take
        """
        if self.current_section == 3:
            kdd = KDD_SEC.get(3, 0.25)
            distance = kdd * current_speed
            distance = np.clip(distance, 44, 70)
            location, _ = self.waypoint_line.get_lookahead_location(vehicle_location, distance)
            point = roar_py_interface.RoarPyWaypoint(location, roll_pitch_yaw=np.ndarray([0, 0, 0]), lane_width=0.0)
            return point
        if self.current_section in [5, 7]:
            kdd = KDD_SEC.get(self.current_section, 0.25)
            distance = kdd * current_speed
            distance = np.clip(distance, 30, 70)
            location, _ = self.waypoint_line.get_lookahead_location(vehicle_location, distance)
            point = roar_py_interface.RoarPyWaypoint(location, roll_pitch_yaw=np.ndarray([0, 0, 0]), lane_width=0.0)
            return point
        if self.current_section in [6]:
            kdd = KDD_SEC.get(6, 0.28)
            distance = kdd * current_speed
            distance = np.clip(distance, 30, 70)
            location, _ = self.waypoint_line.get_lookahead_location(vehicle_location, distance)
            point = roar_py_interface.RoarPyWaypoint(location, roll_pitch_yaw=np.ndarray([0, 0, 0]), lane_width=0.0)
            return point
        if current_speed > 70 and current_speed < 300:
            target_waypoint = self.average_point(current_speed)
        else:
            new_waypoint_index = self.get_lookahead_index(current_speed)
            target_waypoint = self.maneuverable_waypoints[new_waypoint_index]

        return target_waypoint

    def new_RoarPyWaypoint(self, location):
        return roar_py_interface.RoarPyWaypoint(location, roll_pitch_yaw=np.ndarray([0, 0, 0]), lane_width=12.0)


    def average_point(self, current_speed):
        """
        Returns a new averaged waypoint based on the location of a number of other waypoints
        """
        next_waypoint_index = self.get_lookahead_index(current_speed)
        lookahead_value = self.get_lookahead_value(current_speed)
        num_points = lookahead_value * 2

        # Section specific tuning
        if self.current_section == 0:
            num_points = round(lookahead_value * 1.5)
        if self.current_section == 3:
            next_waypoint_index = self.current_waypoint_idx + 22
            num_points = 35
        if self.current_section == 4:
            num_points = lookahead_value + 5
            next_waypoint_index = self.current_waypoint_idx + 24
        if self.current_section == 5:
            # num_points = round(lookahead_value * 1.1)
            num_points = lookahead_value
        if self.current_section == 6:
            num_points = lookahead_value
            # num_points = 5
            next_waypoint_index = self.current_waypoint_idx + 28
        if self.current_section == 7:
            # Jolt between sections 6 and 7 likely due to the differences in lookahead values and steering multipliers. 
            num_points = round(lookahead_value * 1.25)
        if self.current_section == 9:
            # (self.current_waypoint_idx + 8) % len(self.maneuverable_waypoints)
            num_points = 0

        if self.current_section in AVG_SECTION:
            num_points = AVG_SECTION[self.current_section]

        start_index_for_avg = (next_waypoint_index - (num_points // 2)) % len(
            self.maneuverable_waypoints
        )

        next_waypoint = self.maneuverable_waypoints[next_waypoint_index]
        next_location = next_waypoint.location

        sample_points = [
            (start_index_for_avg + i) % len(self.maneuverable_waypoints)
            for i in range(0, num_points)
        ]
        if num_points > 3:
            location_sum = reduce(
                lambda x, y: x + y,
                (self.maneuverable_waypoints[i].location for i in sample_points),
            )
            num_points = len(sample_points)
            new_location = location_sum / num_points
            shift_distance = np.linalg.norm(next_location - new_location)
            # How far the averaged target may move off the raw waypoint. This
            # caps the whole averaging lever: past 2 m, adding points changes
            # nothing. line_room.py found 1.4-1.8 m of proven width at the
            # corners that matter, so the cap sits right on the scale of the
            # room available and may well be the binding constraint.
            max_shift_distance = SHIFT_SECTION.get(self.current_section, 2.0)
            if self.current_section == 1 and 1 not in SHIFT_SECTION:
                max_shift_distance = 0.2
            if shift_distance > max_shift_distance:
                uv = (new_location - next_location) / shift_distance
                new_location = next_location + uv * max_shift_distance

            target_waypoint = roar_py_interface.RoarPyWaypoint(
                location=new_location,
                roll_pitch_yaw=np.ndarray([0, 0, 0]),
                lane_width=0.0,
            )
            # if next_waypoint_index > 1900 and next_waypoint_index < 2300:
            #   print("AVG: next_ind:" + str(next_waypoint_index) + " next_loc: " + str(next_location)
            #       + " new_loc: " + str(new_location) + " shift:" + str(shift_distance)
            #       + " num_points: " + str(num_points) + " start_ind:" + str(start_index_for_avg)
            #       + " curr_speed: " + str(current_speed))

        else:
            target_waypoint = self.maneuverable_waypoints[next_waypoint_index]

        return target_waypoint
