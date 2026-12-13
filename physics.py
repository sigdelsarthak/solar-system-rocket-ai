"""
physics.py - Full Solar System & Deep-Space 2.5D Orbital Re-Entry Engine.

World size: 12,000 x 7,500 cosmic playground!
  - All 8 planets (Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune)
  - Blazing Sun, Moon (Luna), Europa, Titan
  - 8-body Asteroid Belt (Ceres, Vesta, Pallas, Juno, Eros, Ida, Psyche, Bennu)
  - Iconic Spacecraft & Wonders: ISS, James Webb (JWST), Hubble, Voyager 1,
    Comet Halley, Relay Satellites, and Outer-Space Black Hole "Gargantua"
  - EVERY object is draggable and EVERY planet, base, satellite, or empty space
    coordinate is targetable with 2.5D atmospheric re-entry & course correction!
"""

import math
from brain import PodBrain


WORLD_W = 12000.0
WORLD_H = 7500.0

DEFAULT_LAUNCH_X = 2460.0
DEFAULT_LAUNCH_Y = 3280.0

BULLSEYE_RADIUS = 56.0
ATMO_DRAG = 0.58
FUEL_BURN_RATE = 0.16

DT = 1.0 / 45.0
MAX_STEPS = 540


def default_cosmic_bodies() -> list:
    """28 massive, recognizable, draggable Solar System & deep-space objects."""
    return [
        # --- THE SUN ---
        {"id": "sun",       "name": "THE SUN",      "kind": "sun",       "x": 920.0,   "y": 3750.0, "r": 640.0, "atmo_r": 920.0,  "gm": 280_000_000.0},

        # --- INNER ROCKY PLANETS ---
        {"id": "mercury",   "name": "MERCURY",      "kind": "mercury",   "x": 2050.0,  "y": 4380.0, "r": 125.0, "atmo_r": 0.0,    "gm": 16_000_000.0},
        {"id": "venus",     "name": "VENUS",        "kind": "venus",     "x": 2780.0,  "y": 2480.0, "r": 255.0, "atmo_r": 370.0,  "gm": 52_000_000.0},

        # --- EARTH + LUNA ---
        {"id": "earth",     "name": "EARTH",        "kind": "earth",     "x": 3880.0,  "y": 3840.0, "r": 480.0, "atmo_r": 690.0,  "gm": 125_000_000.0},
        {"id": "moon",      "name": "LUNA",         "kind": "moon",      "x": 3180.0,  "y": 3420.0, "r": 135.0, "atmo_r": 0.0,    "gm": 22_000_000.0},

        # --- MARS ---
        {"id": "mars",      "name": "MARS",         "kind": "mars",      "x": 5120.0,  "y": 2880.0, "r": 285.0, "atmo_r": 410.0,  "gm": 58_000_000.0},

        # --- ASTEROID BELT (8 Draggable Space Rocks!) ---
        {"id": "ast_ceres",  "name": "CERES",       "kind": "asteroid",  "x": 5880.0,  "y": 1480.0, "r": 88.0,  "atmo_r": 0.0,    "gm": 7_500_000.0},
        {"id": "ast_vesta",  "name": "VESTA",       "kind": "asteroid",  "x": 6020.0,  "y": 2420.0, "r": 76.0,  "atmo_r": 0.0,    "gm": 5_500_000.0},
        {"id": "ast_pallas", "name": "PALLAS",      "kind": "asteroid",  "x": 5760.0,  "y": 3450.0, "r": 72.0,  "atmo_r": 0.0,    "gm": 4_800_000.0},
        {"id": "ast_juno",   "name": "JUNO",        "kind": "asteroid",  "x": 6120.0,  "y": 4240.0, "r": 66.0,  "atmo_r": 0.0,    "gm": 4_000_000.0},
        {"id": "ast_eros",   "name": "EROS",        "kind": "asteroid",  "x": 5860.0,  "y": 5180.0, "r": 62.0,  "atmo_r": 0.0,    "gm": 3_400_000.0},
        {"id": "ast_psyche", "name": "PSYCHE-16",   "kind": "asteroid",  "x": 6260.0,  "y": 5980.0, "r": 74.0,  "atmo_r": 0.0,    "gm": 4_600_000.0},
        {"id": "ast_bennu",  "name": "BENNU",       "kind": "asteroid",  "x": 4560.0,  "y": 4960.0, "r": 58.0,  "atmo_r": 0.0,    "gm": 3_000_000.0},
        {"id": "ast_ida",    "name": "IDA",         "kind": "asteroid",  "x": 4420.0,  "y": 1980.0, "r": 56.0,  "atmo_r": 0.0,    "gm": 2_800_000.0},

        # --- GAS & ICE GIANTS ---
        {"id": "jupiter",   "name": "JUPITER",      "kind": "jupiter",   "x": 7450.0,  "y": 3950.0, "r": 740.0, "atmo_r": 1020.0, "gm": 240_000_000.0},
        {"id": "europa",    "name": "EUROPA",       "kind": "moon",      "x": 6640.0,  "y": 3180.0, "r": 105.0, "atmo_r": 0.0,    "gm": 14_000_000.0},
        {"id": "saturn",    "name": "SATURN",       "kind": "saturn",    "x": 9250.0,  "y": 2480.0, "r": 590.0, "atmo_r": 840.0,  "gm": 185_000_000.0},
        {"id": "titan",     "name": "TITAN",        "kind": "venus",     "x": 8660.0,  "y": 1620.0, "r": 118.0, "atmo_r": 175.0,  "gm": 16_000_000.0},
        {"id": "uranus",    "name": "URANUS",       "kind": "uranus",    "x": 9960.0,  "y": 5180.0, "r": 370.0, "atmo_r": 520.0,  "gm": 95_000_000.0},
        {"id": "neptune",   "name": "NEPTUNE",      "kind": "neptune",   "x": 11120.0, "y": 3620.0, "r": 360.0, "atmo_r": 510.0,  "gm": 92_000_000.0},

        # --- ICONIC SPACECRAFT, COMET & BLACK HOLE ---
        {"id": "iss",       "name": "ISS STATION",  "kind": "station",   "x": 3520.0,  "y": 2980.0, "r": 58.0,  "atmo_r": 0.0,    "gm": 0.0},
        {"id": "jwst",      "name": "JAMES WEBB",   "kind": "jwst",      "x": 4560.0,  "y": 3980.0, "r": 62.0,  "atmo_r": 0.0,    "gm": 0.0},
        {"id": "hubble",    "name": "HUBBLE",       "kind": "satellite", "x": 3340.0,  "y": 4620.0, "r": 48.0,  "atmo_r": 0.0,    "gm": 0.0},
        {"id": "sat_comms", "name": "STARLINK HUB", "kind": "satellite", "x": 4960.0,  "y": 2040.0, "r": 46.0,  "atmo_r": 0.0,    "gm": 0.0},
        {"id": "voyager",   "name": "VOYAGER 1",    "kind": "satellite", "x": 8520.0,  "y": 5520.0, "r": 52.0,  "atmo_r": 0.0,    "gm": 0.0},
        {"id": "halley",    "name": "COMET HALLEY", "kind": "comet",     "x": 7420.0,  "y": 1520.0, "r": 72.0,  "atmo_r": 0.0,    "gm": 5_000_000.0},
        {"id": "blackhole", "name": "GARGANTUA BH", "kind": "blackhole", "x": 10680.0, "y": 1560.0, "r": 165.0, "atmo_r": 0.0,    "gm": 220_000_000.0},
    ]


def build_landmarks(bodies: list) -> list:
    """Named landing sites anchored onto Earth, Mars, Moon, Jupiter, and Saturn."""
    by_id = {b["id"]: b for b in bodies}
    specs = [
        # Earth landmarks (relative to Earth center in units of Earth R)
        ("earth", "Cape Canaveral",   -0.52, -0.32),
        ("earth", "North Pole Base",   0.04, -0.82),
        ("earth", "London Pad",       -0.12, -0.54),
        ("earth", "Sahara Outpost",    0.16, -0.22),
        ("earth", "Amazon Basin",     -0.44,  0.24),
        ("earth", "Tokyo Bay",         0.64, -0.26),
        ("earth", "Sydney Harbor",     0.58,  0.48),
        ("earth", "South Pole Dome",  -0.06,  0.82),
        # Mars landmarks
        ("mars",  "Olympus Mons",     -0.36, -0.26),
        ("mars",  "Jezero Crater",     0.28,  0.22),
        # Lunar landmark
        ("moon",  "Tranquility Base",  0.18, -0.15),
        # Giant planet cloud beacons
        ("jupiter", "Great Red Spot", -0.24,  0.34),
        ("saturn",  "Ring Beacon",     0.0,  -0.42),
    ]
    out = []
    for body_id, name, ox, oy in specs:
        b = by_id.get(body_id)
        if not b:
            continue
        out.append({
            "body_id": body_id,
            "name": name,
            "ox": ox,
            "oy": oy,
            "x": round(b["x"] + ox * b["r"], 1),
            "y": round(b["y"] + oy * b["r"], 1),
        })
    return out


class MissionConfig:
    """Entire Solar System state with 27 draggable objects, landmarks, and universal target."""

    def __init__(self):
        self.launch_x = DEFAULT_LAUNCH_X
        self.launch_y = DEFAULT_LAUNCH_Y
        self.objects = default_cosmic_bodies()
        self.landmarks = build_landmarks(self.objects)
        # Default target: Cape Canaveral on Earth (right in view when zoomed in!)
        first_lm = self.landmarks[0]
        self.target_x = first_lm["x"]
        self.target_y = first_lm["y"]
        self.target_name = first_lm["name"]
        self.target_body_id = first_lm["body_id"]

    def _body_by_id(self, bid: str):
        for o in self.objects:
            if o["id"] == bid:
                return o
        return None

    def set_target(self, x: float, y: float, name: str = None, body_id: str = None) -> None:
        self.target_x = max(120.0, min(WORLD_W - 120.0, float(x)))
        self.target_y = max(120.0, min(WORLD_H - 120.0, float(y)))
        self.target_body_id = body_id

        # Detect which planet/moon/satellite the user clicked inside (if any)
        if self.target_body_id is None:
            for obj in self.objects:
                if math.hypot(self.target_x - obj["x"], self.target_y - obj["y"]) <= obj["r"] + 34.0:
                    self.target_body_id = obj["id"]
                    if name is None:
                        if obj["r"] >= 130.0:
                            lat = round(-((self.target_y - obj["y"]) / obj["r"]) * 85.0, 1)
                            ns = "N" if lat >= 0 else "S"
                            name = f"{obj['name']} {abs(lat):.0f}°{ns}"
                        else:
                            name = obj["name"]
                    break

        if name:
            self.target_name = name
        else:
            self.target_name = f"DEEP SPACE ({int(self.target_x)}, {int(self.target_y)})"

    def move_object(self, obj_id: str, x: float, y: float) -> None:
        nx = max(180.0, min(WORLD_W - 180.0, float(x)))
        ny = max(180.0, min(WORLD_H - 180.0, float(y)))
        if obj_id == "launch":
            self.launch_x = nx
            self.launch_y = ny
            return

        for obj in self.objects:
            if obj["id"] == obj_id:
                dx = nx - obj["x"]
                dy = ny - obj["y"]
                obj["x"] = nx
                obj["y"] = ny
                # Keep landmarks anchored to their planet when dragged!
                for lm in self.landmarks:
                    if lm["body_id"] == obj_id:
                        lm["x"] = round(obj["x"] + lm["ox"] * obj["r"], 1)
                        lm["y"] = round(obj["y"] + lm["oy"] * obj["r"], 1)
                # Keep target anchored if the user targeted this object!
                if self.target_body_id == obj_id:
                    self.target_x += dx
                    self.target_y += dy
                return

    def mission_inputs(self) -> list:
        dx = self.target_x - self.launch_x
        dy = self.target_y - self.launch_y
        dist = math.hypot(dx, dy)
        ang = math.atan2(dy, dx)
        return [
            math.sin(ang),
            math.cos(ang),
            min(2.0, dist / 4500.0),
            max(-1.0, min(1.0, (self.launch_x - WORLD_W * 0.5) / (WORLD_W * 0.5))),
            max(-1.0, min(1.0, (self.launch_y - WORLD_H * 0.5) / (WORLD_H * 0.5))),
        ]

    def to_dict(self) -> dict:
        return {
            "world_w": WORLD_W,
            "world_h": WORLD_H,
            "launch_x": self.launch_x,
            "launch_y": self.launch_y,
            "objects": [dict(o) for o in self.objects],
            "landmarks": [dict(l) for l in self.landmarks],
            "target_x": self.target_x,
            "target_y": self.target_y,
            "target_name": self.target_name,
            "target_body_id": self.target_body_id,
            "bullseye_r": BULLSEYE_RADIUS,
        }


def simulate_pod(
    brain: PodBrain,
    config: MissionConfig,
    record_frames: bool = False,
) -> dict:
    """
    Fast interplanetary 2.5D simulation across all 27 Solar System objects.
    Automatically scales launch energy and steering authority to target distance
    so launching from Earth->Moon, Earth->Mars, or Sun->Neptune all feel great!
    """
    tx = config.target_x
    ty = config.target_y
    target_bid = config.target_body_id

    # Fast local tuple view of all bodies for tight physics loop performance
    bodies = [
        (o["id"], o["name"], o["kind"], o["x"], o["y"], o["r"], o["atmo_r"], o["gm"])
        for o in config.objects
    ]

    target_body = None
    for b in bodies:
        if b[0] == target_bid:
            target_body = b
            break
    target_has_atmo = target_body is not None and target_body[6] > 0.0
    capture_r = max(BULLSEYE_RADIUS, (target_body[5] * 0.14) if target_body is not None else BULLSEYE_RADIUS)

    start_dist = math.hypot(tx - config.launch_x, ty - config.launch_y)
    # Distance-adapted orbital injection speed & course-correction authority
    base_speed = max(560.0, min(2150.0, 480.0 + start_dist * 0.28))
    steer_accel = max(860.0, min(2100.0, 720.0 + start_dist * 0.16))
    terminal_radius = max(560.0, min(1250.0, 420.0 + start_dist * 0.14))

    launch_angle, launch_speed = brain.decide_launch(config.mission_inputs(), base_speed)

    x = config.launch_x
    y = config.launch_y
    vx = math.cos(launch_angle) * launch_speed
    vy = math.sin(launch_angle) * launch_speed

    fuel = 1.0
    alt_km = 260.0
    entered_target_atmo = False
    guidance_ever = False
    peak_heat = 0.0
    status = "lost"
    final_dist = 99999.0
    min_dist_to_target = start_dist
    hit_object_name = None

    # Compact per-frame array:
    # [x, y, guidance_on(0/1), gx, gy, vx, vy, heat(0..1), alt_km]
    frames = [] if record_frames else None

    for step in range(MAX_STEPS):
        d_target = math.hypot(x - tx, y - ty)
        if d_target < min_dist_to_target:
            min_dist_to_target = d_target

        ax = 0.0
        ay = 0.0
        in_any_atmo = False
        in_target_atmo = False
        active_atmo_density = 0.0
        crashed_name = None
        docked_bullseye = False

        # 1. Accumulate real Newtonian gravity & check atmospheres/collisions across the Solar System
        for bid, bname, bkind, bx, by, br, batmo, bgm in bodies:
            dx = x - bx
            dy = y - by
            dist = math.hypot(dx, dy)

            # Realistic Hill-sphere gravity reach: dramatic slingshots near any planet,
            # moon, asteroid, or black hole without hijacking rockets across the whole map
            hill_r = max(br * 2.9, 440.0)
            if bgm > 0.0 and dist < hill_r and dist > 1.0:
                # Smooth taper to zero at the Hill sphere boundary
                taper = 1.0 - (dist / hill_r) ** 2
                if bid == target_bid and dist < br:
                    g = (bgm / (br * br)) * 0.25 * taper
                else:
                    eff_r = max(dist, br * 0.85)
                    g = (bgm / (eff_r * eff_r)) * taper
                inv_d = 1.0 / dist
                ax -= dx * inv_d * g
                ay -= dy * inv_d * g

            # Target arrival vs obstacle collision
            if bid == target_bid:
                if batmo > 0.0 and dist <= batmo:
                    in_any_atmo = True
                    in_target_atmo = True
                    if not entered_target_atmo:
                        entered_target_atmo = True
                        alt_km = 120.0
                    active_atmo_density = max(active_atmo_density, math.exp(-2.3 * (alt_km / 120.0)))
                elif br < 120.0 and dist <= max(br * 0.95, BULLSEYE_RADIUS):
                    docked_bullseye = True
                    break
                elif br >= 120.0 and batmo == 0.0 and d_target <= BULLSEYE_RADIUS:
                    docked_bullseye = True
                    break
            else:
                # Non-target body: crash if touching its core; graze atmosphere if passing through outer halo
                if dist <= br * 0.90:
                    crashed_name = bname
                    break
                if batmo > 0.0 and dist <= batmo:
                    in_any_atmo = True
                    alt_f = max(0.0, min(1.0, (dist - br) / max(1.0, batmo - br)))
                    active_atmo_density = max(active_atmo_density, math.exp(-2.6 * alt_f))

        if docked_bullseye:
            final_dist = d_target
            status = "bullseye"
            if record_frames:
                frames.append([round(x, 1), round(y, 1), 1, 0.0, 0.0, round(vx, 1), round(vy, 1), 0.0, 0.0])
            break

        if crashed_name is not None:
            status = "crashed_object"
            hit_object_name = crashed_name
            if record_frames:
                frames.append([round(x, 1), round(y, 1), 0, 0.0, 0.0, round(vx, 1), round(vy, 1), 0.0, round(alt_km, 1)])
            break

        # 2. Atmospheric Drag & Hypersonic Re-entry Heating
        heat = 0.0
        speed_now = math.hypot(vx, vy)
        if in_any_atmo:
            drag = ATMO_DRAG * active_atmo_density * (0.45 + 0.55 * min(2.2, speed_now / 620.0))
            ax -= drag * vx
            ay -= drag * vy
            raw_heat = math.sqrt(active_atmo_density) * ((speed_now / 740.0) ** 3)
            heat = max(0.0, min(1.0, raw_heat * 1.45))
            if heat > peak_heat:
                peak_heat = heat

        # 3. Phase 2: Course-Correction Thrusters (Inside Atmosphere OR Terminal Approach!)
        guidance_on = in_target_atmo or (d_target <= terminal_radius)
        gx = 0.0
        gy = 0.0
        glide = 0.0

        if guidance_on:
            guidance_ever = True
            norm_scale = max(600.0, terminal_radius)
            sensors = [
                max(-1.5, min(1.5, (tx - x) / norm_scale)),
                max(-1.5, min(1.5, (ty - y) / norm_scale)),
                min(2.0, d_target / norm_scale),
                max(-1.5, min(1.5, vx / max(500.0, base_speed))),
                max(-1.5, min(1.5, vy / max(500.0, base_speed))),
                max(0.0, min(1.0, alt_km / 120.0)),
                1.0 if in_target_atmo else -1.0,
                fuel,
            ]
            if fuel > 0.0:
                gx, gy, glide = brain.decide_guidance(sensors)
                mag = math.hypot(gx, gy)
                if mag > 1.0:
                    gx /= mag
                    gy /= mag
                ax += gx * steer_accel
                ay += gy * steer_accel
                fuel = max(0.0, fuel - (mag * 0.65 + glide * 0.25) * FUEL_BURN_RATE * DT)

        # Guaranteed 2.5D vertical descent inside targeted planet's atmosphere (never hovers!)
        if in_target_atmo:
            descend_rate = 74.0 - glide * 52.0
            alt_km = max(0.0, alt_km - descend_rate * DT)
        else:
            alt_km = max(125.0, min(999.0, d_target * 0.22))

        if record_frames and (step % 2 == 0 or guidance_on):
            frames.append([
                round(x, 1),
                round(y, 1),
                1 if guidance_on else 0,
                round(gx, 2),
                round(gy, 2),
                round(vx, 1),
                round(vy, 1),
                round(heat, 2),
                round(alt_km, 1),
            ])

        # 4. Integrate orbital motion
        vx += ax * DT
        vy += ay * DT
        x += vx * DT
        y += vy * DT

        # 5. Check Touchdown / Target Capture
        new_d = math.hypot(x - tx, y - ty)
        if new_d < min_dist_to_target:
            min_dist_to_target = new_d

        if target_has_atmo and target_body is not None:
            tbx, tby, tbr = target_body[3], target_body[4], target_body[5]
            dist_tb = math.hypot(x - tbx, y - tby)
            if entered_target_atmo and new_d <= capture_r:
                final_dist = new_d
                status = "bullseye"
                if record_frames:
                    frames.append([round(x, 1), round(y, 1), 1, 0.0, 0.0, round(vx, 1), round(vy, 1), 0.0, 0.0])
                break
            if entered_target_atmo and alt_km <= 0.0:
                final_dist = new_d
                status = "bullseye" if final_dist <= capture_r else ("landed" if dist_tb <= tbr + 55.0 else "escaped")
                if record_frames:
                    frames.append([round(x, 1), round(y, 1), 1, 0.0, 0.0, round(vx, 1), round(vy, 1), 0.0, 0.0])
                break
        else:
            if new_d <= capture_r:
                final_dist = new_d
                status = "bullseye"
                if record_frames:
                    frames.append([round(x, 1), round(y, 1), 1, 0.0, 0.0, round(vx, 1), round(vy, 1), 0.0, 0.0])
                break

        # 6. Out of Solar System bounds
        if x < -900.0 or x > WORLD_W + 900.0 or y < -900.0 or y > WORLD_H + 900.0:
            status = "escaped"
            break

    # Smooth distance-normalized fitness (clean flybys always beat crashing into obstacles!)
    norm_d = min_dist_to_target / max(800.0, start_dist)
    fitness = max(0.0, 1.25 - norm_d) * 760.0

    if guidance_ever:
        fitness += 220.0
    if entered_target_atmo:
        fitness += 160.0

    err = final_dist if status in ("landed", "bullseye") else min_dist_to_target
    fitness += 820.0 * math.exp(-err / max(220.0, start_dist * 0.16))
    fitness += 600.0 * math.exp(-err / 65.0)

    if status == "crashed_object":
        # Strong proportional penalty so avoiding blocking planets/asteroids always pays off
        fitness *= 0.48
    elif status == "bullseye":
        fitness += 450.0 + 40.0 * fuel

    fitness = max(0.0, fitness)

    result = {
        "fitness": round(fitness, 2),
        "status": status,
        "bullseye": status == "bullseye",
        "entered_atmo": entered_target_atmo,
        "peak_heat": round(peak_heat, 2),
        "hit_object": hit_object_name,
        "landing_dist": round(final_dist, 1) if status in ("landed", "bullseye") else None,
        "min_dist": round(err, 1),
    }

    if record_frames:
        result["frames"] = frames

    return result
