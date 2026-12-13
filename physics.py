"""
physics.py - True 3D Solid-Sphere Solar System Physics with Rapid Aggressive Steering.

Coordinate system (Three.js right-handed Y-up):
  X: Sun (-580) -> Earth (430) -> Mars (860) -> Jupiter (1540) -> Saturn (2180) -> Neptune (3120)
  Y: Vertical inclination above/below the orbital ecliptic plane
  Z: Depth across the Solar System plane

Key Guarantees:
  1. ZERO CLIPPING: Every planet, moon, asteroid, satellite, comet, and black hole
     is a solid 3D sphere. Rockets NEVER pass through or "over" objects—hitting a
     non-target object is an immediate crash, and hitting a target planet's surface
     always touches down right on the 3D surface!
  2. RAPID AGGRESSIVE 3D COURSE CHANGING: High-G lateral steering thrusters ignite
     both when dodging close obstacles AND when entering a planet's 3D atmosphere
     or terminal zone, enabling sharp, dramatic 3D curves around globes and asteroids!
"""

import math
from brain import PodBrain


DEFAULT_LAUNCH_POS = (-15.0, 22.0, 55.0)
BULLSEYE_BASE_R = 28.0

ATMO_DRAG = 0.55
FUEL_BURN_RATE = 0.11

DT = 1.0 / 45.0
MAX_STEPS = 540


def default_cosmic_bodies() -> list:
    """27 massive 3D Solar System & deep-space bodies (X, Y, Z, radius, atmosphere, gravity)."""
    return [
        # --- THE BLAZING SUN ---
        {"id": "sun",        "name": "THE SUN",      "kind": "sun",       "x": -580.0, "y": 0.0,    "z": 0.0,    "r": 210.0, "atmo_r": 270.0, "gm": 5_800_000.0},

        # --- INNER ROCKY PLANETS ---
        {"id": "mercury",    "name": "MERCURY",      "kind": "mercury",   "x": -185.0, "y": -18.0,  "z": 215.0,  "r": 26.0,  "atmo_r": 0.0,   "gm": 280_000.0},
        {"id": "venus",      "name": "VENUS",        "kind": "venus",     "x": 55.0,   "y": 24.0,   "z": -285.0, "r": 48.0,  "atmo_r": 76.0,  "gm": 950_000.0},

        # --- EARTH + LUNA ---
        {"id": "earth",      "name": "EARTH",        "kind": "earth",     "x": 430.0,  "y": 0.0,    "z": 105.0,  "r": 96.0,  "atmo_r": 162.0, "gm": 2_900_000.0},
        {"id": "moon",       "name": "LUNA",         "kind": "moon",      "x": 215.0,  "y": 14.0,   "z": -18.0,  "r": 30.0,  "atmo_r": 0.0,   "gm": 480_000.0},

        # --- MARS ---
        {"id": "mars",       "name": "MARS",         "kind": "mars",      "x": 860.0,  "y": -22.0,  "z": -205.0, "r": 58.0,  "atmo_r": 102.0, "gm": 1_250_000.0},

        # --- 3D ASTEROID BELT (8 Draggable Craggy Space Rocks in 3D!) ---
        {"id": "ast_ceres",  "name": "CERES",        "kind": "asteroid",  "x": 1120.0, "y": 55.0,   "z": -420.0, "r": 26.0,  "atmo_r": 0.0,   "gm": 180_000.0},
        {"id": "ast_vesta",  "name": "VESTA",        "kind": "asteroid",  "x": 1160.0, "y": -38.0,  "z": -180.0, "r": 22.0,  "atmo_r": 0.0,   "gm": 140_000.0},
        {"id": "ast_pallas", "name": "PALLAS",       "kind": "asteroid",  "x": 1095.0, "y": 30.0,   "z": 45.0,   "r": 21.0,  "atmo_r": 0.0,   "gm": 125_000.0},
        {"id": "ast_juno",   "name": "JUNO",         "kind": "asteroid",  "x": 1185.0, "y": -52.0,  "z": 240.0,  "r": 20.0,  "atmo_r": 0.0,   "gm": 110_000.0},
        {"id": "ast_eros",   "name": "EROS",         "kind": "asteroid",  "x": 1110.0, "y": 46.0,   "z": 430.0,  "r": 18.0,  "atmo_r": 0.0,   "gm": 95_000.0},
        {"id": "ast_psyche", "name": "PSYCHE-16",    "kind": "asteroid",  "x": 1230.0, "y": -20.0,  "z": 580.0,  "r": 23.0,  "atmo_r": 0.0,   "gm": 135_000.0},
        {"id": "ast_bennu",  "name": "BENNU",        "kind": "asteroid",  "x": 650.0,  "y": -44.0,  "z": 310.0,  "r": 17.0,  "atmo_r": 0.0,   "gm": 85_000.0},
        {"id": "ast_ida",    "name": "IDA",          "kind": "asteroid",  "x": 625.0,  "y": 48.0,   "z": -330.0, "r": 17.0,  "atmo_r": 0.0,   "gm": 85_000.0},

        # --- GAS & ICE GIANTS ---
        {"id": "jupiter",    "name": "JUPITER",      "kind": "jupiter",   "x": 1560.0, "y": 14.0,   "z": 175.0,  "r": 162.0, "atmo_r": 240.0, "gm": 5_600_000.0},
        {"id": "europa",     "name": "EUROPA",       "kind": "moon",      "x": 1330.0, "y": 32.0,   "z": -45.0,  "r": 24.0,  "atmo_r": 0.0,   "gm": 320_000.0},
        {"id": "saturn",     "name": "SATURN",       "kind": "saturn",    "x": 2210.0, "y": 34.0,   "z": -235.0, "r": 128.0, "atmo_r": 198.0, "gm": 4_400_000.0},
        {"id": "titan",      "name": "TITAN",        "kind": "venus",     "x": 2005.0, "y": -25.0,  "z": -425.0, "r": 28.0,  "atmo_r": 46.0,  "gm": 380_000.0},
        {"id": "uranus",     "name": "URANUS",       "kind": "uranus",    "x": 2670.0, "y": -32.0,  "z": 365.0,  "r": 78.0,  "atmo_r": 124.0, "gm": 2_200_000.0},
        {"id": "neptune",    "name": "NEPTUNE",      "kind": "neptune",   "x": 3140.0, "y": 16.0,   "z": -125.0, "r": 76.0,  "atmo_r": 122.0, "gm": 2_150_000.0},

        # --- ICONIC 3D SPACECRAFT, COMET & BLACK HOLE ---
        {"id": "iss",        "name": "ISS STATION",  "kind": "station",   "x": 330.0,  "y": 54.0,   "z": -72.0,  "r": 17.0,  "atmo_r": 0.0,   "gm": 0.0},
        {"id": "jwst",       "name": "JAMES WEBB",   "kind": "jwst",      "x": 620.0,  "y": -34.0,  "z": 165.0,  "r": 19.0,  "atmo_r": 0.0,   "gm": 0.0},
        {"id": "hubble",     "name": "HUBBLE",       "kind": "satellite", "x": 345.0,  "y": -44.0,  "z": 268.0,  "r": 15.0,  "atmo_r": 0.0,   "gm": 0.0},
        {"id": "sat_comms",  "name": "STARLINK HUB", "kind": "satellite", "x": 760.0,  "y": 46.0,   "z": -92.0,  "r": 15.0,  "atmo_r": 0.0,   "gm": 0.0},
        {"id": "voyager",    "name": "VOYAGER 1",    "kind": "satellite", "x": 2440.0, "y": -60.0,  "z": 225.0,  "r": 17.0,  "atmo_r": 0.0,   "gm": 0.0},
        {"id": "halley",     "name": "COMET HALLEY", "kind": "comet",     "x": 1520.0, "y": 135.0,  "z": -445.0, "r": 22.0,  "atmo_r": 0.0,   "gm": 140_000.0},
        {"id": "blackhole",  "name": "GARGANTUA BH", "kind": "blackhole", "x": 2860.0, "y": 90.0,   "z": -530.0, "r": 56.0,  "atmo_r": 0.0,   "gm": 5_400_000.0},
    ]


def build_3d_landmarks(bodies: list) -> list:
    """Named 3D surface landing zones anchored cleanly onto 3D planet spheres."""
    by_id = {b["id"]: b for b in bodies}
    # Unit normal (nx, ny, nz) on each planet's 3D sphere
    specs = [
        ("earth",   "Cape Canaveral",  -0.68,  0.42,  0.60),
        ("earth",   "North Pole Base",  0.00,  0.98,  0.20),
        ("earth",   "London Orbital",  -0.24,  0.76,  0.60),
        ("earth",   "Sahara Outpost",   0.35,  0.34,  0.87),
        ("earth",   "Tokyo Bay",        0.86,  0.38,  0.34),
        ("earth",   "Amazon Basin",    -0.58, -0.25,  0.77),
        ("earth",   "South Pole Dome",  0.05, -0.98,  0.19),
        ("earth",   "Far-Side Base",    0.72, -0.15, -0.68),
        ("mars",    "Olympus Mons",    -0.62,  0.38,  0.69),
        ("mars",    "Jezero Crater",    0.45,  0.25,  0.86),
        ("moon",    "Tranquility Base",-0.55,  0.35,  0.76),
        ("jupiter", "Great Red Spot",  -0.42, -0.34,  0.84),
        ("saturn",  "Ring Beacon",     -0.55,  0.60,  0.58),
    ]
    out = []
    for bid, name, nx, ny, nz in specs:
        b = by_id.get(bid)
        if not b:
            continue
        norm = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        ux, uy, uz = nx / norm, ny / norm, nz / norm
        out.append({
            "body_id": bid,
            "name": name,
            "nx": ux, "ny": uy, "nz": uz,
            "x": round(b["x"] + ux * b["r"], 2),
            "y": round(b["y"] + uy * b["r"], 2),
            "z": round(b["z"] + uz * b["r"], 2),
        })
    return out


class MissionConfig:
    """Full 3D Solar System state with 27 solid draggable bodies and 3D targeting."""

    def __init__(self):
        self.launch_x, self.launch_y, self.launch_z = DEFAULT_LAUNCH_POS
        self.objects = default_cosmic_bodies()
        self.landmarks = build_3d_landmarks(self.objects)
        lm0 = self.landmarks[0]
        self.target_x = lm0["x"]
        self.target_y = lm0["y"]
        self.target_z = lm0["z"]
        self.target_name = lm0["name"]
        self.target_body_id = lm0["body_id"]

    def set_target(self, x: float, y: float, z: float, name: str = None, body_id: str = None) -> None:
        self.target_x = max(-900.0, min(3600.0, float(x)))
        self.target_y = max(-650.0, min(650.0, float(y)))
        self.target_z = max(-1400.0, min(1400.0, float(z)))
        self.target_body_id = body_id

        # If target lies on/inside a planet sphere, project cleanly onto its exact 3D surface!
        if self.target_body_id is None:
            for obj in self.objects:
                d = math.sqrt(
                    (self.target_x - obj["x"]) ** 2
                    + (self.target_y - obj["y"]) ** 2
                    + (self.target_z - obj["z"]) ** 2
                )
                if d <= obj["r"] + 16.0:
                    self.target_body_id = obj["id"]
                    break

        if self.target_body_id is not None:
            for obj in self.objects:
                if obj["id"] == self.target_body_id:
                    if obj["r"] >= 24.0:
                        dx = self.target_x - obj["x"]
                        dy = self.target_y - obj["y"]
                        dz = self.target_z - obj["z"]
                        d = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
                        self.target_x = obj["x"] + (dx / d) * obj["r"]
                        self.target_y = obj["y"] + (dy / d) * obj["r"]
                        self.target_z = obj["z"] + (dz / d) * obj["r"]
                        if name is None:
                            lat = round(math.degrees(math.asin(max(-1.0, min(1.0, dy / d)))), 0)
                            ns = "N" if lat >= 0 else "S"
                            name = f"{obj['name']} {int(abs(lat))}°{ns}"
                    else:
                        self.target_x = obj["x"]
                        self.target_y = obj["y"]
                        self.target_z = obj["z"]
                        if name is None:
                            name = obj["name"]
                    break

        self.target_name = name or f"DEEP SPACE ({int(self.target_x)}, {int(self.target_y)}, {int(self.target_z)})"

    def move_object(self, obj_id: str, x: float, y: float, z: float) -> None:
        nx = max(-850.0, min(3500.0, float(x)))
        ny = max(-450.0, min(450.0, float(y)))
        nz = max(-1200.0, min(1200.0, float(z)))
        if obj_id == "launch":
            self.launch_x, self.launch_y, self.launch_z = nx, ny, nz
            return

        for obj in self.objects:
            if obj["id"] == obj_id:
                dx = nx - obj["x"]
                dy = ny - obj["y"]
                dz = nz - obj["z"]
                obj["x"], obj["y"], obj["z"] = nx, ny, nz
                for lm in self.landmarks:
                    if lm["body_id"] == obj_id:
                        lm["x"] = round(obj["x"] + lm["nx"] * obj["r"], 2)
                        lm["y"] = round(obj["y"] + lm["ny"] * obj["r"], 2)
                        lm["z"] = round(obj["z"] + lm["nz"] * obj["r"], 2)
                if self.target_body_id == obj_id:
                    self.target_x += dx
                    self.target_y += dy
                    self.target_z += dz
                return

    def to_dict(self) -> dict:
        return {
            "launch_x": self.launch_x,
            "launch_y": self.launch_y,
            "launch_z": self.launch_z,
            "objects": [dict(o) for o in self.objects],
            "landmarks": [dict(l) for l in self.landmarks],
            "target_x": self.target_x,
            "target_y": self.target_y,
            "target_z": self.target_z,
            "target_name": self.target_name,
            "target_body_id": self.target_body_id,
            "bullseye_r": BULLSEYE_BASE_R,
        }


def simulate_pod(
    brain: PodBrain,
    config: MissionConfig,
    record_frames: bool = False,
) -> dict:
    """
    True 3D solid-sphere orbital simulation with rapid aggressive course-changing.

    - NEVER passes through or clips inside any planet, moon, asteroid, or satellite.
    - Fires aggressive 3D lateral thrusters when swerving around close obstacles
      OR when banking sharply inside a planet's 3D atmosphere / terminal zone!
    """
    tx, ty, tz = config.target_x, config.target_y, config.target_z
    target_bid = config.target_body_id

    bodies = [
        (o["id"], o["name"], o["kind"], o["x"], o["y"], o["z"], o["r"], o["atmo_r"], o["gm"])
        for o in config.objects
    ]

    target_body = None
    for b in bodies:
        if b[0] == target_bid:
            target_body = b
            break

    target_r = target_body[6] if target_body is not None else 0.0
    capture_r = max(BULLSEYE_BASE_R, target_r * 0.28) if target_r >= 24.0 else max(BULLSEYE_BASE_R, target_r * 1.25)

    start_dist = math.sqrt(
        (tx - config.launch_x) ** 2
        + (ty - config.launch_y) ** 2
        + (tz - config.launch_z) ** 2
    )

    # Distance-scaled launch velocity & HIGH-AUTHORITY aggressive steering acceleration!
    base_speed = max(185.0, min(720.0, 140.0 + start_dist * 0.23))
    aggressive_steer_accel = max(460.0, min(1350.0, 380.0 + start_dist * 0.34))
    terminal_radius = max(195.0, min(460.0, 155.0 + start_dist * 0.14))

    vx, vy, vz = brain.decide_launch(base_speed)
    x, y, z = config.launch_x, config.launch_y, config.launch_z

    fuel = 1.0
    entered_atmo = False
    guidance_ever = False
    evaded_obstacle = False
    peak_heat = 0.0
    status = "lost"
    final_dist = 99999.0
    min_dist_to_target = start_dist
    hit_object_name = None

    # Compact 3D per-frame telemetry:
    # [x, y, z, mode(0=space,1=atmo/terminal,2=aggressive_evade), gx, gy, gz, vx, vy, vz, heat]
    frames = [] if record_frames else None

    for step in range(MAX_STEPS):
        d_target = math.sqrt((x - tx) ** 2 + (y - ty) ** 2 + (z - tz) ** 2)
        if d_target < min_dist_to_target:
            min_dist_to_target = d_target

        ax = 0.0
        ay = 0.0
        az = 0.0
        in_any_atmo = False
        in_target_atmo = False
        atmo_density = 0.0
        crashed_name = None
        landed_target_planet = False
        docked_bullseye = False

        # Nearest threatening non-target obstacle for active evasive swerve sensors!
        near_obs_dx = 0.0
        near_obs_dy = 0.0
        near_obs_dz = 0.0
        near_obs_danger = 0.0

        for bid, bname, bkind, bx, by, bz, br, batmo, bgm in bodies:
            dx = x - bx
            dy = y - by
            dz = z - bz
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)

            # 1. Realistic Hill-Sphere 3D Newtonian Gravity
            hill_r = max(br * 3.1, 165.0)
            if bgm > 0.0 and dist < hill_r and dist > 0.5:
                taper = 1.0 - (dist / hill_r) ** 2
                eff_r = max(dist, br * 0.92)
                g = (bgm / (eff_r * eff_r)) * taper
                inv_d = 1.0 / dist
                ax -= dx * inv_d * g
                ay -= dy * inv_d * g
                az -= dz * inv_d * g

            # 2. Solid 3D Sphere Collision / Landing Check (ZERO CLIPPING!)
            if bid == target_bid:
                if batmo > 0.0 and dist <= batmo:
                    in_any_atmo = True
                    in_target_atmo = True
                    entered_atmo = True
                    alt_f = max(0.0, min(1.0, (dist - br) / max(1.0, batmo - br)))
                    atmo_density = max(atmo_density, math.exp(-2.3 * alt_f))

                if br >= 24.0:
                    # Solid planet/moon surface touchdown!
                    if dist <= br + 1.5:
                        # Project cleanly onto exact 3D sphere surface
                        inv_d = 1.0 / max(dist, 1e-4)
                        x = bx + dx * inv_d * br
                        y = by + dy * inv_d * br
                        z = bz + dz * inv_d * br
                        final_dist = math.sqrt((x - tx) ** 2 + (y - ty) ** 2 + (z - tz) ** 2)
                        if final_dist < min_dist_to_target:
                            min_dist_to_target = final_dist
                        landed_target_planet = True
                        break
                    # Also allow precision touchdown when skimming right over the target pad
                    if d_target <= capture_r and dist <= br + capture_r * 0.65:
                        final_dist = d_target
                        docked_bullseye = True
                        break
                else:
                    # Small satellite / comet / station capture
                    if dist <= max(br * 1.15, BULLSEYE_BASE_R):
                        final_dist = d_target
                        docked_bullseye = True
                        break
            else:
                # Non-target solid sphere: NEVER allowed to pass through or clip inside!
                if dist <= br + 1.5:
                    crashed_name = bname
                    break

                # Obstacle-avoidance radar envelope
                danger_r = br * 2.5 + 42.0
                if dist < danger_r:
                    danger = max(0.0, min(1.0, 1.0 - (dist - br) / max(1.0, danger_r - br)))
                    if danger > near_obs_danger:
                        near_obs_danger = danger
                        inv_d = 1.0 / max(dist, 1e-4)
                        # Vector pointing AWAY from obstacle center
                        near_obs_dx = dx * inv_d
                        near_obs_dy = dy * inv_d
                        near_obs_dz = dz * inv_d

                if batmo > 0.0 and dist <= batmo:
                    in_any_atmo = True
                    alt_f = max(0.0, min(1.0, (dist - br) / max(1.0, batmo - br)))
                    atmo_density = max(atmo_density, math.exp(-2.5 * alt_f))

        if docked_bullseye:
            status = "bullseye"
            if record_frames:
                frames.append([round(x, 1), round(y, 1), round(z, 1), 1, 0.0, 0.0, 0.0, round(vx, 1), round(vy, 1), round(vz, 1), 0.0])
            break

        if landed_target_planet:
            status = "bullseye" if final_dist <= capture_r else "landed"
            if record_frames:
                frames.append([round(x, 1), round(y, 1), round(z, 1), 1, 0.0, 0.0, 0.0, round(vx, 1), round(vy, 1), round(vz, 1), 0.0])
            break

        if crashed_name is not None:
            status = "crashed_object"
            hit_object_name = crashed_name
            if record_frames:
                frames.append([round(x, 1), round(y, 1), round(z, 1), 0, 0.0, 0.0, 0.0, round(vx, 1), round(vy, 1), round(vz, 1), 0.0])
            break

        # 3. Deep-space empty target capture (when user targeted open 3D space)
        if target_bid is None and d_target <= capture_r:
            final_dist = d_target
            status = "bullseye"
            if record_frames:
                frames.append([round(x, 1), round(y, 1), round(z, 1), 1, 0.0, 0.0, 0.0, round(vx, 1), round(vy, 1), round(vz, 1), 0.0])
            break

        # 4. Atmospheric Drag & Real Hypersonic Re-entry Heating
        heat = 0.0
        spd_now = math.sqrt(vx * vx + vy * vy + vz * vz)
        if in_any_atmo:
            drag = ATMO_DRAG * atmo_density * (0.45 + 0.55 * min(2.2, spd_now / 260.0))
            ax -= drag * vx
            ay -= drag * vy
            az -= drag * vz
            raw_heat = math.sqrt(atmo_density) * ((spd_now / 285.0) ** 3)
            heat = max(0.0, min(1.0, raw_heat * 1.45))
            if heat > peak_heat:
                peak_heat = heat

        # 5. Phase 2: RAPID AGGRESSIVE 3D COURSE CHANGING!
        # Engages inside atmosphere, in terminal approach, OR when swerving around an obstacle!
        evading = near_obs_danger > 0.18
        terminal = in_target_atmo or (d_target <= terminal_radius)
        mode = 2 if (evading and not in_target_atmo) else (1 if terminal else 0)

        gx = gy = gz = 0.0
        if mode > 0:
            guidance_ever = True
            if evading:
                evaded_obstacle = True

            norm_s = max(240.0, terminal_radius)
            v_norm = max(220.0, base_speed)
            sensors = [
                max(-1.5, min(1.5, (tx - x) / norm_s)),
                max(-1.5, min(1.5, (ty - y) / norm_s)),
                max(-1.5, min(1.5, (tz - z) / norm_s)),
                min(2.0, d_target / norm_s),
                max(-1.5, min(1.5, vx / v_norm)),
                max(-1.5, min(1.5, vy / v_norm)),
                max(-1.5, min(1.5, vz / v_norm)),
                near_obs_dx,
                near_obs_dy,
                near_obs_dz,
                near_obs_danger,
                1.0 if in_target_atmo else -1.0,
            ]

            if fuel > 0.0:
                gx, gy, gz = brain.decide_guidance(sensors)
                gmag = math.sqrt(gx * gx + gy * gy + gz * gz)
                if gmag > 1.0:
                    gx /= gmag
                    gy /= gmag
                    gz /= gmag

                # Aggressive high-G lateral steering burst!
                # Even higher burst authority when actively dodging an obstacle or banking in atmosphere
                burst = 1.35 if (evading or in_target_atmo) else 1.0
                ax += gx * aggressive_steer_accel * burst
                ay += gy * aggressive_steer_accel * burst
                az += gz * aggressive_steer_accel * burst

                fuel = max(0.0, fuel - gmag * FUEL_BURN_RATE * DT)

        if record_frames and (step % 2 == 0 or mode > 0):
            frames.append([
                round(x, 1), round(y, 1), round(z, 1),
                mode,
                round(gx, 2), round(gy, 2), round(gz, 2),
                round(vx, 1), round(vy, 1), round(vz, 1),
                round(heat, 2),
            ])

        # 6. Integrate 3D orbital motion
        vx += ax * DT
        vy += ay * DT
        vz += az * DT
        x += vx * DT
        y += vy * DT
        z += vz * DT

        # 7. Escaped Solar System bounds
        if x < -1400.0 or x > 4200.0 or abs(y) > 1300.0 or abs(z) > 2200.0:
            status = "escaped"
            break

    # Smooth 3D shaped fitness (zero clipping + strong reward for curving around obstacles!)
    err = final_dist if status in ("landed", "bullseye") else min_dist_to_target
    norm_d = err / max(320.0, start_dist)
    fitness = max(0.0, 1.3 - norm_d) * 780.0

    if guidance_ever:
        fitness += 200.0
    if entered_atmo:
        fitness += 160.0
    if evaded_obstacle and status != "crashed_object":
        fitness += 110.0

    fitness += 880.0 * math.exp(-err / max(110.0, start_dist * 0.16))
    fitness += 640.0 * math.exp(-err / max(24.0, capture_r * 1.1))

    if status == "crashed_object":
        # Heavy crash penalty so rockets ALWAYS evolve to curve cleanly around blocking planets/objects
        fitness *= 0.40
    elif status == "bullseye":
        fitness += 520.0 + 40.0 * fuel

    fitness = max(0.0, fitness)

    result = {
        "fitness": round(fitness, 2),
        "status": status,
        "bullseye": status == "bullseye",
        "entered_atmo": entered_atmo,
        "evaded": evaded_obstacle and status != "crashed_object",
        "peak_heat": round(peak_heat, 2),
        "hit_object": hit_object_name,
        "landing_dist": round(final_dist, 1) if status in ("landed", "bullseye") else None,
        "min_dist": round(err, 1),
    }

    if record_frames:
        result["frames"] = frames

    return result
