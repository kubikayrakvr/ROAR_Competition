import numpy as np
import os
import csv
import math
from collections import deque
from typing import List, Tuple
from SpeedData import SpeedData
import roar_py_interface


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_sections(name, default=""):
    """Parse "2:3.45,6:3.4" into {2: 3.45, 6: 3.4}."""
    out = {}
    for part in os.environ.get(name, default).split(","):
        if ":" in part:
            k, _, v = part.partition(":")
            try:
                out[int(k.strip())] = float(v)
            except ValueError:
                pass
    return out


# Tuning hooks for sweeping corner speed against a live server without editing
# this file between runs.  Both unset in competition, so they are a no-op there.
MU_SCALE = _env_float("ROAR_MU_SCALE", 1.0)
MU_SECTION = _env_sections("ROAR_MU_SECTION")
BRAKE_K = _env_float("ROAR_BRAKE_K", 825.0)
# Per-section braking point, "2:825,1:840" (section:K).  Lets a later braking
# point be kept where it is safe and pulled back only in the corners that crash.
# Unset = no-op.
BRAKE_K_SEC = _env_sections("ROAR_BRAKE_K_SEC")
# Section 3 runs on the second throttle model, whose grip constant is separate
# from MU_SECTION.  Hammertime (Summer 2026 3rd) ran 3.7; the time-loss
# analysis shows section 3 at 2.49 g against 2.7 g elsewhere.
MU_S3_MODEL2 = _env_float("ROAR_MU_S3_MODEL2", 3.6)


def _env_lap_sections(name, default=""):
    """Parse "2:4:3.17,3:4:3.17" (lap:section:mu) into {(2, 4): 3.17, (3, 4): 3.17}."""
    out = {}
    for part in os.environ.get(name, default).split(","):
        bits = part.split(":")
        if len(bits) == 3:
            try:
                out[(int(bits[0]), int(bits[1]))] = float(bits[2])
            except ValueError:
                pass
    return out


# Per-lap grip (Kimball Jags, Fall 2025: per-lap mu beat one value for all
# laps).  Lap 1 starts from rest and enters corners differently, so a grip
# that is safe on laps 2-3 can crash on lap 1 and vice versa.  Overrides
# MU_SECTION / MU_S3_MODEL2 for that lap and section.  Submitted: section 4 at
# 3.2 on every lap (the most it takes before the exit drifts to the fence).
MU_LAP = _env_lap_sections("ROAR_MU_LAP", "1:4:3.2,2:4:3.2,3:4:3.2")

# Corner speed is exhausted - every section is a straight plus a single corner,
# so `mu` only acts over ~150 m and sections 2/6 DNF the moment it moves.  What
# has never been tuned is the *shape* of the braking: these four knobs decide
# how hard and how long the car slows once it has decided to, rather than how
# fast it may go.  All default to the values the 320.25 s run used.
LIGHT_BRAKE = _env_float("ROAR_LIGHT_BRAKE", 0.6)   # drag applied while at throttle
SPEED_CHG = _env_float("ROAR_SPEED_CHG", 2.4)       # kph/tick assumed for hysteresis
BRAKE_CAP = _env_float("ROAR_BRAKE_CAP", 8.0)       # max ticks of a latched hard brake
# Fractional latch: brake_ticks = excess / BRAKE_DIV is rounded to whole ticks,
# which splits corner entry speeds into two modes one full-brake tick
# (~3.4 km/h) apart.  With this on, the whole part is braked fully and the
# remainder is applied as a partial brake on the last latched tick, so the
# braking impulse varies smoothly with the excess.  0 = off (original).
# Submitted: on (1.0).
BRAKE_FRAC = _env_float("ROAR_BRAKE_FRAC", 1.0)
# Sections where the fractional release must NOT act (e.g. "4": section 4 has
# its own release fix and learned exit correction tuned to the original brake).
BRAKE_FRAC_SKIP = {int(p) for p in os.environ.get("ROAR_BRAKE_FRAC_SKIP", "").split(",") if p.strip().isdigit()}
# Fractional onset: the mirror of BRAKE_FRAC at the start of a braking zone.
# On the tick before the speed ratio is predicted to cross the brake
# threshold, brake for the share of that tick after the crossing, so the onset
# no longer snaps to whole ticks.  Only fires while closing on a braking point
# fast (ratio rising > ONSET_MIN_DP per tick), never mid-corner.  0 = off.
ONSET_FRAC = _env_float("ROAR_ONSET_FRAC", 0.0)
# Per-section speed cap for the fractional release, "9:130" (section:km/h).
# Above the cap the release brake stays full.  In section 9 one release pattern
# (39 hard ticks + partial) lets go at 134 km/h and crashed 4 of 11 laps; every
# safe lap releases at <= 129.6.  Unset = no cap.
FRAC_VMAX = _env_sections("ROAR_FRAC_VMAX")
# Upper edge of that band: partials above it (mid-braking, ~210 km/h in s9)
# stay allowed; they carry most of the gain and never crashed.
FRAC_VHI = _env_float("ROAR_FRAC_VHI", 1000.0)


def _env_guard(name, default=""):
    """Parse "9:132:180" (section:lo:hi km/h, comma-separated) into {9: (132, 180)}."""
    out = {}
    for part in os.environ.get(name, default).split(","):
        bits = part.split(":")
        if len(bits) == 3:
            try:
                out[int(bits[0])] = (float(bits[1]), float(bits[2]))
            except ValueError:
                pass
    return out


# Release guard: in section 9, between 132 and 180 km/h, a brake that was hard
# on the previous tick may not drop to a partial value; it stays full.  This
# turns the one release pattern that let go at 134 km/h (and could swing the
# exit into the fence) into the safe 40-hard-tick version.
REL_GUARD = _env_guard("ROAR_REL_GUARD", "9:132:180")


def _env_bump(name):
    """Parse "9:180:0.42:0.5:0.5" into {9: (180, 0.42, 0.5, 0.5)}."""
    out = {}
    for part in os.environ.get(name, "").split(","):
        bits = part.split(":")
        if len(bits) == 5:
            try:
                out[int(bits[0])] = tuple(float(x) for x in bits[1:])
            except ValueError:
                pass
    return out


FRAC_BUMP = _env_bump("ROAR_FRAC_BUMP")
ONSET_L = _env_float("ROAR_ONSET_L", 0.0)
# Per-section strength of the fractional release (1 = full, 0 = off).
# Submitted: half strength in section 4 (0.75 crashes at the section-4 exit).
FRAC_SEC = _env_sections("ROAR_FRAC_SEC", "4:0.5")
# Per-lap override, "2:4:0.75,3:4:0.75" (lap:section:strength).
FRAC_LAP = _env_lap_sections("ROAR_FRAC_LAP")
ONSET_SKIP = {int(p) for p in os.environ.get("ROAR_ONSET_SKIP", "").split(",") if p.strip().isdigit()}
ONSET_MIN_DP = _env_float("ROAR_ONSET_MIN_DP", 0.004)
# kph of overspeed per latched brake tick (1st-place value).  Hammertime's 2.5
# was A/B'd on 2026-12-10, but the harness leaked ROAR_BRAKE_DIV into the
# control runs, so that comparison is void; full-brake tick counts were the
# same (120-122/lap) at 2.5 and 3.0, i.e. braking is saturated and this knob
# is near-inert.  Kept at the proven value.
BRAKE_DIV = _env_float("ROAR_BRAKE_DIV", 3.0)       # kph of overspeed per latched tick
EARLY_THR = _env_float("ROAR_EARLY_THR", 2.5)       # "speed already moving fast" cutoff
RAMP_START = _env_float("ROAR_RAMP_START", 0.3)     # throttle floor while a brake latch winds down
RAMP_INC = _env_float("ROAR_RAMP_INC", 0.03)        # throttle added per tick during that ramp
RAMP_INC_S9 = _env_float("ROAR_RAMP_INC_S9", 0.06)
RAMP_S3 = _env_float("ROAR_RAMP_S3", 0.2)
RAMP_S6 = _env_float("ROAR_RAMP_S6", 0.3)


def distance_p_to_p(
    p1: roar_py_interface.RoarPyWaypoint, p2: roar_py_interface.RoarPyWaypoint
):
    return np.linalg.norm(p2.location[:2] - p1.location[:2])

def new_location_index(vehicle_location, current_idx, locations) -> int:
    for i in range(current_idx, len(locations) + current_idx):
        ind = i % len(locations)
        if np.linalg.norm(vehicle_location[:2] - locations[ind][:2]) < 3:
            return ind
    min_dist = 1000
    min_ind = current_idx
    for i in range(0, 20):
        ind = (current_idx + i) % len(locations)
        d = np.linalg.norm(vehicle_location[:2] - locations[ind][:2])
        if d < min_dist:
            min_dist = d
            min_ind = ind
    return min_ind

class ThrottleController:
    display_debug = False
    debug_strings = deque(maxlen=1000)

    def __init__(self):
        self.lap = 1            # set by the agent each tick; used by MU_LAP
        self.max_radius = 10000
        self.max_speed = 300
        self.intended_distance_increment = [15] * 13
        self.dist_index = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        self.intended_target_distance = [0, 30, 60, 90, 120, 140, 170]
        self.target_distance = [0, 30, 60, 90, 120, 150, 180]
        self.close_index = 0
        self.mid_index = 1
        self.far_index = 2
        self.tick_counter = 0
        self.previous_speed = 1.0
        self.brake_ticks = 0
        self.prev_brake = deque([0]*20, maxlen=20)
        self.prev_throttle = deque([0]*20, maxlen=20)
        self.prev_locations = deque(maxlen=20)
        self.current_location_idx = 0
        self.location_and_radius = self.load_location_and_radius_data(
            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "waypoints", "location_with_radius"))


    def reset_after_teleport(self, vehicle_location=None):
        """Clear braking/speed history after a respawn (2nd-place fix).

        Also re-find current_location_idx with a full search: like
        filter_waypoints, new_location_index falls back to the stale index
        when nothing is within 3 m of the respawn point.
        """
        if vehicle_location is not None and len(self.location_and_radius):
            locs = np.asarray([l[:2] for l in self.location_and_radius], dtype=float)
            d = np.linalg.norm(locs - np.asarray(vehicle_location[:2], dtype=float), axis=1)
            self.current_location_idx = int(np.argmin(d))
        self.previous_speed = 1.0
        self.brake_ticks = 0
        self.prev_brake = deque([0] * 20, maxlen=20)
        self.prev_throttle = deque([0] * 20, maxlen=20)
        self.prev_locations = deque(maxlen=20)

    # def __del__(self):
    #     print("done")

    def run(
        self, waypoints, current_location, current_speed, current_section, additional_waypoints
    ) -> Tuple[float, float, int]:
        self.tick_counter += 1
        self.current_location_idx = new_location_index(
            current_location, self.current_location_idx, self.location_and_radius)

        if current_section in [3]:
            throttle, brake, speed_data, debug_str = self.get_throttle_and_brake_2(
                current_location, current_speed, current_section, additional_waypoints)
        else:
           throttle, brake, speed_data, debug_str = self.get_throttle_and_brake(
                current_location, current_speed, current_section, waypoints)

        # Release guard (ROAR_REL_GUARD="9:132:180"): in that section, while
        # coming off a hard brake between those speeds, keep braking fully.
        # Stops the s9 pattern that releases at 134 km/h when BRAKE_FRAC is on.
        g = REL_GUARD.get(current_section)
        if (g is not None and self.prev_brake and self.prev_brake[0] > 0.5
                and brake < 1 and g[0] < current_speed < g[1]):
            throttle, brake = -1, 1

        gear = max(1, int(current_speed / _env_float("ROAR_GEAR_DIV", 60.0)))
        if throttle < 0:
            gear = -1

        # self.dprint("--- " + str(throttle) + " " + str(brake)
        #             + " steer " + str(steering)
        #             + "     loc x,z" + str(self.agent.vehicle.transform.location.x)
        #             + " " + str(self.agent.vehicle.transform.location.z))

        self.prev_locations.appendleft(current_location)
        self.previous_speed = current_speed

        # ------- NEW stuff ----------
        br_count = self.num_ticks_with_brake_on()
        speed_excess = current_speed - speed_data.recommended_speed_now
        # Hand-set throttle while a latched brake winds down (values from the
        # 1st-place code).  RAMP_* hooks scale them for tuning; unset = unchanged.
        if current_section == 3:
            if 0 < self.brake_ticks and self.brake_ticks < 5 and speed_excess < 8 and br_count > 5:
                throttle = RAMP_S3
        elif current_section == 4:
            if 0 < self.brake_ticks and self.brake_ticks < 5 and speed_excess < 8 and br_count > 4:
                prev_throttle = max(RAMP_START, self.prev_throttle[0])
                throttle = prev_throttle + RAMP_INC
        elif current_section == 6:
            if 0 < self.brake_ticks and self.brake_ticks < 3 and speed_excess < 8 and br_count > 5:
                # prev_throttle = max(0.27, self.prev_throttle[0])
                # throttle = prev_throttle + 0.03
                throttle = RAMP_S6
        elif current_section == 9 and current_speed < 150:
            if 0 < self.brake_ticks and self.brake_ticks < 8 and speed_excess < 20 and br_count > 5:
                prev_throttle = max(RAMP_START, self.prev_throttle[0])
                throttle = prev_throttle + RAMP_INC_S9
        elif 0 < self.brake_ticks and self.brake_ticks < 5 and speed_excess < 8 and br_count > 5:
            prev_throttle = max(RAMP_START, self.prev_throttle[0])
            throttle = prev_throttle + RAMP_INC

        if self.brake_ticks > 0 and brake > 0:
            self.brake_ticks -= 1

        # throttle = 0.05 * (100 - current_speed)
        self.prev_throttle.appendleft(throttle)
        self.prev_brake.appendleft(brake)
        return throttle, brake, gear, speed_data, debug_str
    
    def num_ticks_with_brake_on(self):
        count = 0
        for b in self.prev_brake:
            if b > 0:
                count += 1
            else:
                return count
        return count

    def get_throttle_and_brake(
        self, current_location, current_speed, current_section, waypoints
    ):
        """
        Returns throttle and brake values based off the car's current location and the radius of the approaching turn
        """

        self._brake_k = BRAKE_K_SEC.get(current_section, BRAKE_K)
        self._cur_sec = current_section
        nextWaypoint = self.get_next_interesting_waypoints(current_location, waypoints)
        r1 = self.get_radius(nextWaypoint[self.close_index : self.close_index + 3])
        r2 = self.get_radius(nextWaypoint[self.mid_index : self.mid_index + 3])
        r3 = self.get_radius(nextWaypoint[self.far_index : self.far_index + 3])

        target_speed1 = self.get_target_speed(r1, current_section)
        target_speed2 = self.get_target_speed(r2, current_section)
        target_speed3 = self.get_target_speed(r3, current_section)

        close_distance = self.target_distance[self.close_index] + 3
        mid_distance = self.target_distance[self.mid_index]
        far_distance = self.target_distance[self.far_index]
        speed_data = []
        speed_data.append(
            self.speed_for_turn(1, r1, close_distance, target_speed1, current_speed)
        )
        speed_data.append(
            self.speed_for_turn(2, r2, mid_distance, target_speed2, current_speed)
        )
        speed_data.append(
            self.speed_for_turn(3, r3, far_distance, target_speed3, current_speed)
        )

        if current_speed > 100:
            # at high speed use larger spacing between points to look further ahead and detect wide turns.
            if current_section != 9:
                r4 = self.get_radius(
                    [
                        nextWaypoint[self.mid_index],
                        nextWaypoint[self.mid_index + 2],
                        nextWaypoint[self.mid_index + 4],
                    ]
                )
                target_speed4 = self.get_target_speed(r4, current_section)
                speed_data.append(
                    self.speed_for_turn(4, r4, close_distance, target_speed4, current_speed)
                )

            r5 = self.get_radius(
                [
                    nextWaypoint[self.close_index],
                    nextWaypoint[self.close_index + 3],
                    nextWaypoint[self.close_index + 6],
                ]
            )
            target_speed5 = self.get_target_speed(r5, current_section)
            speed_data.append(
                self.speed_for_turn(5, r5, close_distance, target_speed5, current_speed)
            )

        update = self.select_speed(speed_data)

        self.print_speed(
            " -- SPEED: ",
            speed_data[0].recommended_speed_now,
            speed_data[1].recommended_speed_now,
            speed_data[2].recommended_speed_now,
            (0 if len(speed_data) < 4 else speed_data[3].recommended_speed_now),
            current_speed,
        )

        throttle, brake = self.speed_data_to_throttle_and_brake(update)
        self.dprint("--- throt " + str(throttle) + " brake " + str(brake) + "---")
        debug_str = ""
        for i, sd in enumerate(speed_data):
            debug_str += f"R{i}={speed_data[i].r:.0f} "

        return throttle, brake, update, debug_str

    def _release_frac(self, pom, tpc):
        """Brake strength for a hard-brake tick.  1.0 unless BRAKE_FRAC is on and
        the speed ratio is predicted to cross below the brake threshold before
        the next tick; then only the part of this tick before the crossing is
        braked, so the release no longer snaps to whole ticks."""
        dp = getattr(self, "_pom_dp", None)
        sec = getattr(self, "_cur_sec", -1)
        if not BRAKE_FRAC or dp is None or dp >= 0 or sec in BRAKE_FRAC_SKIP:
            return 1
        if sec in FRAC_VMAX and FRAC_VMAX[sec] < getattr(self, "_cur_speed", 0.0) < FRAC_VHI:
            return 1
        thr = 1 + tpc
        nxt = pom + dp
        if nxt >= thr:
            return 1
        frac = (pom - thr) / (pom - nxt)      # 0..1: share of the tick still above threshold
        frac = float(min(1.0, max(0.0, frac * BRAKE_FRAC)))
        # Per-section strength (ROAR_FRAC_SEC="4:0.5"): blend between the
        # whole-tick brake (0) and the full fractional release (1).
        strength = FRAC_LAP.get((getattr(self, "lap", 1), sec), FRAC_SEC.get(sec))
        if strength is not None:
            frac = 1.0 - strength * (1.0 - frac)
        # Partial-brake bump (ROAR_FRAC_BUMP="9:180:0.42:0.5:0.5" =
        # sec:min_kmh:lo:hi:new): a mid-zone partial in [lo, hi) above min_kmh
        # is raised to new.  In s9 a 0.45-0.47 partial at 210 km/h ends the
        # brake zone at 134 km/h and a swingy exit that can touch the fence.
        b = FRAC_BUMP.get(sec)
        if b is not None and getattr(self, "_cur_speed", 0.0) > b[0] and b[1] <= frac < b[2]:
            frac = b[3]
        return frac

    def speed_data_to_throttle_and_brake(self, speed_data: SpeedData):
        """
        Converts speed data into throttle and brake values
        """

        # self.dprint("dist=" + str(round(speed_data.distance_to_section)) + " cs=" + str(round(speed_data.current_speed, 2))
        #             + " ts= " + str(round(speed_data.target_speed_at_distance, 2))
        #             + " maxs= " + str(round(speed_data.recommended_speed_now, 2)) + " pcnt= " + str(round(percent_of_max, 2)))

        percent_of_max = speed_data.current_speed / speed_data.recommended_speed_now
        self._cur_speed = speed_data.current_speed
        avg_speed_change_per_tick = SPEED_CHG  # Speed decrease in kph per tick
        percent_change_per_tick = 0.075  # speed drop for one time-tick of braking
        true_percent_change_per_tick = round(
            avg_speed_change_per_tick / (speed_data.current_speed + 0.001), 5
        )
        speed_up_threshold = 0.9
        throttle_decrease_multiple = 0.7
        throttle_increase_multiple = 1.25
        brake_threshold_multiplier = 1.0
        percent_speed_change = (speed_data.current_speed - self.previous_speed) / (
            self.previous_speed + 0.0001
        )  # avoid division by zero
        speed_change = round(speed_data.current_speed - self.previous_speed, 3)
        prev_pom = getattr(self, "_pom_prev", None)
        self._pom_dp = None if prev_pom is None else percent_of_max - prev_pom
        self._pom_prev = percent_of_max

        if (ONSET_FRAC and self.brake_ticks <= 0 and self._pom_dp is not None
                and self._pom_dp > ONSET_MIN_DP
                and getattr(self, "_cur_sec", -1) not in BRAKE_FRAC_SKIP):
            thr = 1 + brake_threshold_multiplier * true_percent_change_per_tick
            nxt = percent_of_max + self._pom_dp
            if percent_of_max <= thr < nxt:
                frac = (nxt - thr) / self._pom_dp    # share of the coming tick past the threshold
                return -1, float(min(1.0, max(0.0, frac * ONSET_FRAC)))

        if percent_of_max > 1:
            # Consider slowing down
            # if speed_data.current_speed > 200:  # Brake earlier at higher speeds
            #     brake_threshold_multiplier = 0.9

            if percent_of_max > 1 + (
                brake_threshold_multiplier * true_percent_change_per_tick
            ):
                if self.brake_ticks > 0:
                    self.dprint(
                        "tb: tick "
                        + str(self.tick_counter)
                        + " brake: counter "
                        + str(self.brake_ticks)
                    )
                    return -1, self._release_frac(percent_of_max, true_percent_change_per_tick)

                # if speed is not decreasing fast, hit the brake.
                if self.brake_ticks <= 0 and speed_change < EARLY_THR:
                    # start braking, and set for how many ticks to brake
                    self.brake_ticks = round((speed_data.current_speed - speed_data.recommended_speed_now) / BRAKE_DIV)
                    self.brake_ticks = min(int(BRAKE_CAP), self.brake_ticks)
                    # self.brake_ticks = 1, or (1 or 2 but not more)
                    # print(f"tick {self.tick_counter} set brake_ticks={self.brake_ticks} s {speed_data.current_speed:.1f} rec {speed_data.recommended_speed_now:.1f} s-ch {speed_change:.1f}")
                    self.dprint(
                        "tb: tick "
                        + str(self.tick_counter)
                        + " brake: initiate counter "
                        + str(self.brake_ticks)
                    )
                    rel = self._release_frac(percent_of_max, true_percent_change_per_tick)
                    # Onset evening (ROAR_ONSET_L, 0 = off).  Braking starts on the
                    # first tick past the threshold, so it is 0..1 tick late
                    # (x = share of the last tick already past it).  The braking
                    # point is tuned to the average lateness, so a start that is
                    # earlier than L brakes only part of this tick: its effective
                    # start moves to L.  Starts later than L are left alone.
                    dp = self._pom_dp
                    thr = 1 + brake_threshold_multiplier * true_percent_change_per_tick
                    if (ONSET_L > 0 and dp is not None and dp > 0
                            and getattr(self, "_cur_sec", -1) not in ONSET_SKIP):
                        x = min(1.0, max(0.0, (percent_of_max - thr) / dp))
                        if x < ONSET_L:
                            rel = min(rel, 1.0 - (ONSET_L - x))
                    return -1, rel

                else:
                    # speed is already dropping fast, ok to throttle because the effect of throttle is delayed
                    self.dprint(
                        "tb: tick "
                        + str(self.tick_counter)
                        + " brake: throttle early1: sp_ch="
                        + str(percent_speed_change)
                    )
                    self.brake_ticks = 0  # done slowing down. clear brake_ticks
                    return 1, 0
            else:
                if speed_change >= EARLY_THR:
                    # speed is already dropping fast, ok to throttle because the effect of throttle is delayed
                    self.dprint(
                        "tb: tick "
                        + str(self.tick_counter)
                        + " brake: throttle early2: sp_ch="
                        + str(percent_speed_change)
                    )
                    self.brake_ticks = 0  # done slowing down. clear brake_ticks
                    return 1, 0

                # TODO: Try to get rid of coasting. Unnecessary idle time that could be spent speeding up or slowing down
                throttle_to_maintain = self.get_throttle_to_maintain_speed(
                    speed_data.current_speed
                )

                if percent_of_max > 1.02 or percent_speed_change > (
                    -true_percent_change_per_tick / 2
                ):
                    self.dprint(
                        "tb: tick "
                        + str(self.tick_counter)
                        + " brake: throttle down: sp_ch="
                        + str(percent_speed_change)
                    )
                    # print(f"light thr {throttle_to_maintain * throttle_decrease_multiple:1.2f} tick {str(self.tick_counter)}")
                    return (1, LIGHT_BRAKE)  # light break, while keeping throttle on.
                else:
                    # print(f"extra light br {percent_of_max:1.2f} tick {str(self.tick_counter)}")
                    return (1, 0.1)  # light break, while keeping throttle on.
        else:
            self.brake_ticks = 0  # done slowing down. clear brake_ticks
            # Speed up
            if speed_change >= EARLY_THR:
                # speed is dropping fast, ok to throttle because the effect of throttle is delayed
                self.dprint(
                    "tb: tick "
                    + str(self.tick_counter)
                    + " throttle: full speed drop: sp_ch="
                    + str(percent_speed_change)
                )
                return 1, 0
            if percent_of_max < speed_up_threshold:
                self.dprint(
                    "tb: tick "
                    + str(self.tick_counter)
                    + " throttle full: p_max="
                    + str(percent_of_max)
                )
                return 1, 0
            throttle_to_maintain = self.get_throttle_to_maintain_speed(
                speed_data.current_speed
            )
            if percent_of_max < 0.98 or true_percent_change_per_tick < -0.01:
                self.dprint(
                    "tb: tick "
                    + str(self.tick_counter)
                    + " throttle up: sp_ch="
                    + str(percent_speed_change)
                )
                return throttle_to_maintain * throttle_increase_multiple, 0
            else:
                self.dprint(
                    "tb: tick "
                    + str(self.tick_counter)
                    + " throttle maintain: sp_ch="
                    + str(percent_speed_change)
                )
                return throttle_to_maintain, 0

    # used to detect when speed is dropping due to brakes applied earlier. speed delta has a steep negative slope.
    def isSpeedDroppingFast(self, percent_change_per_tick: float, current_speed):
        """
        Detects if the speed of the car is dropping quickly.
        Returns true if the speed is dropping fast
        """
        percent_speed_change = (current_speed - self.previous_speed) / (
            self.previous_speed + 0.0001
        )  # avoid division by zero
        return percent_speed_change < (-percent_change_per_tick / 2)

    # find speed_data with smallest recommended speed
    def select_speed(self, speed_data: List[SpeedData]):
        """
        Selects the smallest speed out of the speeds provided
        """
        min_speed = 1000
        index_of_min_speed = -1
        for i, sd in enumerate(speed_data):
            if sd.recommended_speed_now < min_speed:
                min_speed = sd.recommended_speed_now
                index_of_min_speed = i

        if index_of_min_speed != -1:
            return speed_data[index_of_min_speed]
        else:
            return speed_data[0]

    def get_throttle_to_maintain_speed(self, current_speed: float):
        """
        Returns a throttle value to maintain the current speed
        """
        throttle = 0.75 + current_speed / 500
        return throttle

    def speed_for_turn(
        self, name, r, distance: float, target_speed: float, current_speed: float
    ):
        """Generates a SpeedData object with the target speed for the far

        Args:
            distance (float): Distance from the start of the curve
            target_speed (float): Target speed of the curve
            current_speed (float): Current speed of the car

        Returns:
            SpeedData: A SpeedData object containing the distance to the corner, current speed, target speed, and max speed
        """
        # Takes in a target speed and distance and produces a speed that the car should target. Returns a SpeedData object

        # BRAKE_K sets how late the car brakes: it is the effective
        # deceleration in this "how fast may I be, `distance` before a corner
        # that needs `target_speed`" curve.  Raising it brakes later.  Exposed
        # so it can be tuned against a live server; default 825 is unchanged.
        d = (1 / 675) * (target_speed**2) + distance
        max_speed = math.sqrt(getattr(self, "_brake_k", BRAKE_K) * d)
        return SpeedData(distance, current_speed, target_speed, max_speed, name, r)

    def get_next_interesting_waypoints(self, current_location, more_waypoints):
        """Returns a list of waypoints that are approximately as far as specified in intended_target_distance from the current location

        Args:
            current_location (roar_py_interface.RoarPyWaypoint): The current location of the car
            more_waypoints ([roar_py_interface.RoarPyWaypoint]): A list of waypoints

        Returns:
            [roar_py_interface.RoarPyWaypoint]: A list of waypoints within specified distances of the car
        """
        # Returns a list of waypoints that are approximately as far as the given in intended_target_distance from the current location

        # return a list of points with distances approximately as given
        # in intended_target_distance[] from the current location.
        points = []
        dist = []  # for debugging
        start = roar_py_interface.RoarPyWaypoint(
            current_location, np.ndarray([0, 0, 0]), 0.0
        )
        # start = self.agent.vehicle.transform
        points.append(start)
        self.target_distance[0] = 0
        curr_dist = 0
        num_points = 0
        for p in more_waypoints:
            end = p
            num_points += 1
            # print("start " + str(start) + "\n- - - - -\n")
            # print("end " + str(end) +     "\n- - - - -\n")
            curr_dist += distance_p_to_p(start, end)
            # curr_dist += start.location.distance(end.location)
            if curr_dist > self.intended_target_distance[len(points)]:
                self.target_distance[len(points)] = curr_dist
                points.append(end)
                dist.append(curr_dist)
            start = end
            if len(points) >= len(self.intended_target_distance):
                break

        self.dprint("wp dist " + str(dist))
        return points

    def get_radius(self, wp: List[roar_py_interface.RoarPyWaypoint]):
        """Returns the radius of a curve given 3 waypoints using the Menger Curvature Formula

        Args:
            wp ([roar_py_interface.RoarPyWaypoint]): A list of 3 RoarPyWaypoints

        Returns:
            float: The radius of the curve made by the 3 given waypoints
        """

        point1 = (wp[0].location[0], wp[0].location[1])
        point2 = (wp[1].location[0], wp[1].location[1])
        point3 = (wp[2].location[0], wp[2].location[1])

        return self.get_radius_from_points(point1, point2, point3)

    def get_radius_from_points(self, point1, point2, point3):
        # Calculating length of all three sides
        len_side_1 = round(math.dist(point1, point2), 3)
        len_side_2 = round(math.dist(point2, point3), 3)
        len_side_3 = round(math.dist(point1, point3), 3)

        small_num = 2

        if len_side_1 < small_num or len_side_2 < small_num or len_side_3 < small_num:
            return self.max_radius

        # sp is semi-perimeter
        sp = (len_side_1 + len_side_2 + len_side_3) / 2

        # Calculating area using Herons formula
        area_squared = sp * (sp - len_side_1) * (sp - len_side_2) * (sp - len_side_3)
        if area_squared < small_num:
            return self.max_radius

        # Calculating curvature using Menger curvature formula
        radius = (len_side_1 * len_side_2 * len_side_3) / (4 * math.sqrt(area_squared))

        return radius

    def get_radius_from_locations(self, loc1, loc2, loc3):
        point1 = (loc1[0], loc1[1])
        point2 = (loc2[0], loc2[1])
        point3 = (loc3[0], loc3[1])
        return self.get_radius_from_points(point1, point2, point3)

    def get_target_speed(self, radius: float, current_section: int):
        """Returns a target speed based on the radius of the turn and the section it is in

        Args:
            radius (float): The calculated radius of the turn
            current_section (int): The current section of the track the car is in

        Returns:
            float: The maximum speed the car can go around the corner at
        """

        # Per-section grip, tuned section-by-section against a live CARLA
        # server.  Baseline (2.75 default; 3.35/3.3/2.85/3.3/2.1 for sections
        # 2/3/4/6/9) ran 321.25 s; these values run 320.25 s, repeatably and
        # with zero collisions.
        #
        # It had to be done one section at a time: a GLOBAL +2 % is already a
        # DNF, because sections 2 and 6 sit exactly on their limit and reject
        # any extra corner speed at all.  Section 4 gave the most (-0.50 s at
        # +10 %) and DNFs at +11 %.  Section 9's low 2.1 is deliberate - it
        # sets the car up for the start/finish straight, and moving it in
        # EITHER direction costs 0.2-1.0 s, so it is left alone.
        mu = 2.75

        if radius >= self.max_radius:
            return self.max_speed

        if current_section == 0:
            mu = 3.05
        if current_section == 1:
            mu = 2.97
        if current_section == 2:
            # Was 3.35 and genuinely pinned there - but only against the OLD
            # line.  Opening that corner from 54.5 m to 63.6 m moved the
            # constraint with the radius, exactly as sqrt(mu.g.R) predicts, and
            # 3.45 now runs clean where it used to DNF.  3.55 still DNFs.
            mu = 3.45
        if current_section == 3:
            mu = 3.36
        if current_section == 4:
            mu = 3.14     # DNFs at 3.17
        if current_section == 5:
            mu = 2.98
        if current_section == 6:
            mu = 3.3      # at its limit - do not raise
        if current_section == 7:
            mu = 2.85
        if current_section == 8:
            mu = 2.98
        if current_section == 9:
            mu = 2.1      # low on purpose; hurts if moved either way

        # Per-section grip trim, so corner speed can be tuned against a live
        # server without editing this file between runs.  MU_SCALE is a global
        # multiplier; MU_SECTION overrides individual sections, e.g.
        #   ROAR_MU_SCALE=1.02
        #   ROAR_MU_SECTION="2:3.45,6:3.4"
        # Both are unset in competition, so this is a no-op there.
        mu *= MU_SCALE
        if current_section in MU_SECTION:
            mu = MU_SECTION[current_section]
        if (self.lap, current_section) in MU_LAP:
            mu = MU_LAP[(self.lap, current_section)]

        target_speed = math.sqrt(mu * 9.81 * radius) * 3.6

        return max(
            20, min(target_speed, self.max_speed)
        )  # clamp between 20 and max_speed

    def print_speed(
        self, text: str, s1: float, s2: float, s3: float, s4: float, curr_s: float
    ):
        """
        Prints debug speed values
        """
        self.dprint(
            text
            + " s1= "
            + str(round(s1, 2))
            + " s2= "
            + str(round(s2, 2))
            + " s3= "
            + str(round(s3, 2))
            + " s4= "
            + str(round(s4, 2))
            + " cspeed= "
            + str(round(curr_s, 2))
        )

    # debug print
    def dprint(self, text):
        """
        Prints debug text
        """
        if self.display_debug:
            print(text)
            self.debug_strings.append(text)

    def get_throttle_and_brake_2(self, current_location, current_speed, current_section, waypoints):
        self._cur_sec = current_section
        locations = self.sample_locations(current_location)
        speed_data = []
        num_radiuses = len(self.target_distance)-6
        radius = [0] * num_radiuses
        distances = [0] * num_radiuses
        for ind in range(num_radiuses):
            l1, l2, l3 = locations[ind], locations[ind+3], locations[ind+6]
            distances[ind] = self.target_distance[ind+3]
            radius[ind] = self.get_radius_from_locations(l1, l2, l3)

        break_early_d = 3
        for i in range(len(distances)):
            if distances[i] > break_early_d:
                distances[i] -= break_early_d

        debug_str = ""
        for ind in range(num_radiuses):
            target_speed = self.get_target_speed_new(radius[ind], current_section, current_location)
            speed_data.append(
              self.speed_for_turn_new(ind, radius[ind], distances[ind], target_speed, current_speed, current_section))
            debug_str += f"r{ind}={radius[ind]:.0f} "

        update = self.select_speed(speed_data)
        throttle, brake = self.speed_data_to_throttle_and_brake(update)
        return throttle, brake, update, debug_str
    
    def sample_locations(self, current_location):
        increments = [10] * 19
        points = []
        dist = []  # for debugging
        start = self.location_and_radius[self.current_location_idx] 
        points.append(start)
        curr_dist = 0
        total_dist = 0
        self.target_distance = [0] * len(increments)

        for i in range(1000):
            ind = (self.current_location_idx + i) % len(self.location_and_radius)
            end = self.location_and_radius[ind]
            d = np.linalg.norm(end[:2] - start[:2])
            curr_dist += d
            total_dist += d
            if curr_dist > increments[len(points)]:
                self.target_distance[len(points)] = total_dist
                points.append(end)
                dist.append(curr_dist)
                curr_dist = 0
            start = end
            if len(points) >= len(increments):
                break

        prev_points = []
        prev_distances = []
        for d in [30, 20, 10]:
            point, actual_dist = self.get_previous_location_at_distance(current_location, d)
            if actual_dist > 0:
                prev_points.append(point)
                prev_distances.append(-actual_dist)

        points = prev_points + points
        self.target_distance = prev_distances + self.target_distance
        dist = prev_distances + dist
        # print(f"wp{len(points)} dist{len(dist)} {str(dist)}")
        return points

    def get_previous_location_at_distance(self, current_location, target_distance):
        if len(self.prev_locations) < 10:
            return current_location, 0
        accumulated_distance = 0
        start = current_location
        for i in range(len(self.prev_locations)):
            p1 = self.prev_locations[i]
            accumulated_distance += np.linalg.norm(p1[:2] - start[:2])
            if accumulated_distance > target_distance:
                return p1, accumulated_distance
            start = p1

        return current_location, 0

    def speed_for_turn_new(
        self, name, r, distance: float, target_speed: float, current_speed: float, current_section: int
    ):
        # Takes in a target speed and distance and produces a speed that the car should target. Returns a SpeedData object
        if distance <= 0:
            max_speed = target_speed
            return SpeedData(distance, current_speed, target_speed, max_speed, name, r)

        a = 170
        if current_speed > 230:
            a = 200
        elif current_speed > 210:
            a = 185
        ticks_without_speed_decrease = 6
        if current_section in [3]:
            ticks_without_speed_decrease = 26

        break_dist = distance - (ticks_without_speed_decrease / 20) * (current_speed / 3.6)
        if break_dist <= 0:
            max_speed = target_speed
        else:
            max_speed = math.sqrt(target_speed**2 + 2 * a * break_dist)
        return SpeedData(distance, current_speed, target_speed, max_speed, name, r)

    def get_target_speed_new(self, radius: float, current_section: int, current_location):
        mu = 2.75
        if radius >= self.max_radius:
            return self.max_speed

        if current_section == 3:
            mu = MU_S3_MODEL2
        if (self.lap, current_section) in MU_LAP:
            mu = MU_LAP[(self.lap, current_section)]

        target_speed = math.sqrt(mu * 9.81 * radius) * 3.6
        return max(20, min(target_speed, self.max_speed))


    def load_location_and_radius_data(self, file_path):
        data = []
        with open(file_path, 'r') as file:
            csv_reader = csv.reader(file)
            for row in csv_reader:
                try:
                    numpy_array = np.array([float(x) for x in row])
                except ValueError:
                    numpy_array = np.array(row)
                data.append(numpy_array)
        return data
