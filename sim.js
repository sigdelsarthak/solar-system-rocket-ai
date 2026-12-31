/**
 * sim.js - Full Browser-Side 3D Solar System Rocket AI Engine.
 *
 * Faithful 1:1 JavaScript port of brain.py, physics.py, and evolution.py
 * so the 3D Solar System Rocket AI runs 24/7 directly in the browser
 * (GitHub Pages, offline file://, or local server) with zero backend needed.
 */
(function (globalScope) {
  "use strict";

  const DEFAULT_LAUNCH_POS = [-15.0, 22.0, 55.0];
  const BULLSEYE_BASE_R = 28.0;
  const ATMO_DRAG = 0.55;
  const FUEL_BURN_RATE = 0.11;
  const DT = 1.0 / 45.0;
  const MAX_STEPS = 540;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function round1(v) {
    return Math.round(v * 10) / 10;
  }

  function round2(v) {
    return Math.round(v * 100) / 100;
  }

  function randUniform(a, b) {
    return a + Math.random() * (b - a);
  }

  function randGauss(mean = 0.0, std = 1.0) {
    let u1 = Math.random();
    const u2 = Math.random();
    if (u1 < 1e-12) u1 = 1e-12;
    const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    return mean + z * std;
  }

  function fastTanh(x) {
    if (x > 12.0) return 1.0;
    if (x < -12.0) return -1.0;
    return Math.tanh(x);
  }

  function wrapAngle(a) {
    while (a > Math.PI) a -= 2.0 * Math.PI;
    while (a < -Math.PI) a += 2.0 * Math.PI;
    return a;
  }

  // ==========================================================================
  //  NEURAL NETWORK & 3D BRAIN (from brain.py)
  // ==========================================================================
  class TinyMLP {
    constructor(nIn, nHidden, nOut, _skipInit = false) {
      this.nIn = nIn;
      this.nHidden = nHidden;
      this.nOut = nOut;
      if (_skipInit) return;

      const s1 = Math.sqrt(2.0 / (nIn + nHidden));
      const s2 = Math.sqrt(2.0 / (nHidden + nOut));

      this.w1 = [];
      this.b1 = [];
      for (let j = 0; j < nHidden; j++) {
        const row = new Float64Array(nIn);
        for (let i = 0; i < nIn; i++) row[i] = randGauss(0.0, s1);
        this.w1.push(row);
        this.b1.push(randGauss(0.0, 0.22));
      }

      this.w2 = [];
      this.b2 = [];
      for (let k = 0; k < nOut; k++) {
        const row = new Float64Array(nHidden);
        for (let j = 0; j < nHidden; j++) row[j] = randGauss(0.0, s2);
        this.w2.push(row);
        this.b2.push(randGauss(0.0, 0.22));
      }
    }

    forward(inputs) {
      const hidden = new Float64Array(this.nHidden);
      for (let j = 0; j < this.nHidden; j++) {
        const row = this.w1[j];
        let s = this.b1[j];
        for (let i = 0; i < this.nIn; i++) {
          s += row[i] * inputs[i];
        }
        hidden[j] = fastTanh(s);
      }

      const outputs = new Array(this.nOut);
      for (let k = 0; k < this.nOut; k++) {
        const row = this.w2[k];
        let s = this.b2[k];
        for (let j = 0; j < this.nHidden; j++) {
          s += row[j] * hidden[j];
        }
        outputs[k] = fastTanh(s);
      }
      return outputs;
    }

    clone() {
      const copy = new TinyMLP(this.nIn, this.nHidden, this.nOut, true);
      copy.w1 = this.w1.map((row) => new Float64Array(row));
      copy.b1 = this.b1.slice();
      copy.w2 = this.w2.map((row) => new Float64Array(row));
      copy.b2 = this.b2.slice();
      return copy;
    }

    mutate(rate = 0.28, strength = 0.20) {
      for (let j = 0; j < this.nHidden; j++) {
        const row = this.w1[j];
        for (let i = 0; i < this.nIn; i++) {
          if (Math.random() < rate) row[i] += randGauss(0.0, strength);
        }
        if (Math.random() < rate) this.b1[j] += randGauss(0.0, strength);
      }
      for (let k = 0; k < this.nOut; k++) {
        const row = this.w2[k];
        for (let j = 0; j < this.nHidden; j++) {
          if (Math.random() < rate) row[j] += randGauss(0.0, strength);
        }
        if (Math.random() < rate) this.b2[k] += randGauss(0.0, strength);
      }
    }
  }

  class PodBrain {
    constructor(yaw = null, pitch = null, speedMult = null, _skipInit = false) {
      if (_skipInit) return;
      this.yaw = yaw !== null && yaw !== undefined ? wrapAngle(yaw) : randUniform(-Math.PI, Math.PI);
      this.pitch = pitch !== null && pitch !== undefined ? clamp(pitch, -1.25, 1.25) : randUniform(-0.45, 0.45);
      this.speedMult = speedMult !== null && speedMult !== undefined ? clamp(speedMult, 0.45, 1.85) : randUniform(0.75, 1.35);
      this.guidanceNet = new TinyMLP(12, 16, 3);
    }

    decideLaunch(baseSpeed) {
      const spd = Math.max(90.0, baseSpeed * this.speedMult);
      const cp = Math.cos(this.pitch);
      return [
        Math.cos(this.yaw) * cp * spd,
        Math.sin(this.pitch) * spd,
        Math.sin(this.yaw) * cp * spd,
      ];
    }

    decideGuidance(sensors) {
      return this.guidanceNet.forward(sensors);
    }

    clone() {
      const copy = new PodBrain(null, null, null, true);
      copy.yaw = this.yaw;
      copy.pitch = this.pitch;
      copy.speedMult = this.speedMult;
      copy.guidanceNet = this.guidanceNet.clone();
      return copy;
    }

    mutate({
      yawStd = 0.12,
      pitchStd = 0.08,
      speedStd = 0.10,
      netRate = 0.28,
      netStrength = 0.22,
    } = {}) {
      this.yaw = wrapAngle(this.yaw + randGauss(0.0, yawStd));
      this.pitch = clamp(this.pitch + randGauss(0.0, pitchStd), -1.25, 1.25);
      this.speedMult = clamp(this.speedMult + randGauss(0.0, speedStd), 0.45, 1.85);
      this.guidanceNet.mutate(netRate, netStrength);
    }
  }

  // ==========================================================================
  //  3D SOLID-SPHERE SOLAR SYSTEM PHYSICS (from physics.py)
  // ==========================================================================
  function defaultCosmicBodies() {
    return [
      // --- THE BLAZING SUN ---
      { id: "sun",        name: "THE SUN",      kind: "sun",       x: -580.0, y: 0.0,    z: 0.0,    r: 210.0, atmo_r: 270.0, gm: 5800000.0 },

      // --- INNER ROCKY PLANETS ---
      { id: "mercury",    name: "MERCURY",      kind: "mercury",   x: -185.0, y: -18.0,  z: 215.0,  r: 26.0,  atmo_r: 0.0,   gm: 280000.0 },
      { id: "venus",      name: "VENUS",        kind: "venus",     x: 55.0,   y: 24.0,   z: -285.0, r: 48.0,  atmo_r: 76.0,  gm: 950000.0 },

      // --- EARTH + LUNA ---
      { id: "earth",      name: "EARTH",        kind: "earth",     x: 430.0,  y: 0.0,    z: 105.0,  r: 96.0,  atmo_r: 162.0, gm: 2900000.0 },
      { id: "moon",       name: "LUNA",         kind: "moon",      x: 215.0,  y: 14.0,   z: -18.0,  r: 30.0,  atmo_r: 0.0,   gm: 480000.0 },

      // --- MARS ---
      { id: "mars",       name: "MARS",         kind: "mars",      x: 860.0,  y: -22.0,  z: -205.0, r: 58.0,  atmo_r: 102.0, gm: 1250000.0 },

      // --- 3D ASTEROID BELT ---
      { id: "ast_ceres",  name: "CERES",        kind: "asteroid",  x: 1120.0, y: 55.0,   z: -420.0, r: 26.0,  atmo_r: 0.0,   gm: 180000.0 },
      { id: "ast_vesta",  name: "VESTA",        kind: "asteroid",  x: 1160.0, y: -38.0,  z: -180.0, r: 22.0,  atmo_r: 0.0,   gm: 140000.0 },
      { id: "ast_pallas", name: "PALLAS",       kind: "asteroid",  x: 1095.0, y: 30.0,   z: 45.0,   r: 21.0,  atmo_r: 0.0,   gm: 125000.0 },
      { id: "ast_juno",   name: "JUNO",         kind: "asteroid",  x: 1185.0, y: -52.0,  z: 240.0,  r: 20.0,  atmo_r: 0.0,   gm: 110000.0 },
      { id: "ast_eros",   name: "EROS",         kind: "asteroid",  x: 1110.0, y: 46.0,   z: 430.0,  r: 18.0,  atmo_r: 0.0,   gm: 95000.0 },
      { id: "ast_psyche", name: "PSYCHE-16",    kind: "asteroid",  x: 1230.0, y: -20.0,  z: 580.0,  r: 23.0,  atmo_r: 0.0,   gm: 135000.0 },
      { id: "ast_bennu",  name: "BENNU",        kind: "asteroid",  x: 650.0,  y: -44.0,  z: 310.0,  r: 17.0,  atmo_r: 0.0,   gm: 85000.0 },
      { id: "ast_ida",    name: "IDA",          kind: "asteroid",  x: 625.0,  y: 48.0,   z: -330.0, r: 17.0,  atmo_r: 0.0,   gm: 85000.0 },

      // --- GAS & ICE GIANTS ---
      { id: "jupiter",    name: "JUPITER",      kind: "jupiter",   x: 1560.0, y: 14.0,   z: 175.0,  r: 162.0, atmo_r: 240.0, gm: 5600000.0 },
      { id: "europa",     name: "EUROPA",       kind: "moon",      x: 1330.0, y: 32.0,   z: -45.0,  r: 24.0,  atmo_r: 0.0,   gm: 320000.0 },
      { id: "saturn",     name: "SATURN",       kind: "saturn",    x: 2210.0, y: 34.0,   z: -235.0, r: 128.0, atmo_r: 198.0, gm: 4400000.0 },
      { id: "titan",      name: "TITAN",        kind: "venus",     x: 2005.0, y: -25.0,  z: -425.0, r: 28.0,  atmo_r: 46.0,  gm: 380000.0 },
      { id: "uranus",     name: "URANUS",       kind: "uranus",    x: 2670.0, y: -32.0,  z: 365.0,  r: 78.0,  atmo_r: 124.0, gm: 2200000.0 },
      { id: "neptune",    name: "NEPTUNE",      kind: "neptune",   x: 3140.0, y: 16.0,   z: -125.0, r: 76.0,  atmo_r: 122.0, gm: 2150000.0 },

      // --- ICONIC 3D SPACECRAFT, COMET & BLACK HOLE ---
      { id: "iss",        name: "ISS STATION",  kind: "station",   x: 330.0,  y: 54.0,   z: -72.0,  r: 17.0,  atmo_r: 0.0,   gm: 0.0 },
      { id: "jwst",       name: "JAMES WEBB",   kind: "jwst",      x: 620.0,  y: -34.0,  z: 165.0,  r: 19.0,  atmo_r: 0.0,   gm: 0.0 },
      { id: "hubble",     name: "HUBBLE",       kind: "satellite", x: 345.0,  y: -44.0,  z: 268.0,  r: 15.0,  atmo_r: 0.0,   gm: 0.0 },
      { id: "sat_comms",  name: "STARLINK HUB", kind: "satellite", x: 760.0,  y: 46.0,   z: -92.0,  r: 15.0,  atmo_r: 0.0,   gm: 0.0 },
      { id: "voyager",    name: "VOYAGER 1",    kind: "satellite", x: 2440.0, y: -60.0,  z: 225.0,  r: 17.0,  atmo_r: 0.0,   gm: 0.0 },
      { id: "halley",     name: "COMET HALLEY", kind: "comet",     x: 1520.0, y: 135.0,  z: -445.0, r: 22.0,  atmo_r: 0.0,   gm: 140000.0 },
      { id: "blackhole",  name: "GARGANTUA BH", kind: "blackhole", x: 2860.0, y: 90.0,   z: -530.0, r: 56.0,  atmo_r: 0.0,   gm: 5400000.0 },
    ];
  }

  function build3DLandmarks(bodies) {
    const byId = new Map();
    for (const b of bodies) byId.set(b.id, b);
    const specs = [
      ["earth",   "Cape Canaveral",   -0.68,  0.42,  0.60],
      ["earth",   "North Pole Base",   0.00,  0.98,  0.20],
      ["earth",   "London Orbital",   -0.24,  0.76,  0.60],
      ["earth",   "Sahara Outpost",    0.35,  0.34,  0.87],
      ["earth",   "Tokyo Bay",         0.86,  0.38,  0.34],
      ["earth",   "Amazon Basin",     -0.58, -0.25,  0.77],
      ["earth",   "South Pole Dome",   0.05, -0.98,  0.19],
      ["earth",   "Far-Side Base",     0.72, -0.15, -0.68],
      ["mars",    "Olympus Mons",     -0.62,  0.38,  0.69],
      ["mars",    "Jezero Crater",     0.45,  0.25,  0.86],
      ["moon",    "Tranquility Base", -0.55,  0.35,  0.76],
      ["jupiter", "Great Red Spot",   -0.42, -0.34,  0.84],
      ["saturn",  "Ring Beacon",      -0.55,  0.60,  0.58],
    ];
    const out = [];
    for (const [bid, name, nx, ny, nz] of specs) {
      const b = byId.get(bid);
      if (!b) continue;
      const norm = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1.0;
      const ux = nx / norm, uy = ny / norm, uz = nz / norm;
      out.push({
        body_id: bid,
        name,
        nx: ux,
        ny: uy,
        nz: uz,
        x: round2(b.x + ux * b.r),
        y: round2(b.y + uy * b.r),
        z: round2(b.z + uz * b.r),
      });
    }
    return out;
  }

  class MissionConfig {
    constructor() {
      this.launch_x = DEFAULT_LAUNCH_POS[0];
      this.launch_y = DEFAULT_LAUNCH_POS[1];
      this.launch_z = DEFAULT_LAUNCH_POS[2];
      this.objects = defaultCosmicBodies();
      this.landmarks = build3DLandmarks(this.objects);
      const lm0 = this.landmarks[0];
      this.target_x = lm0.x;
      this.target_y = lm0.y;
      this.target_z = lm0.z;
      this.target_name = lm0.name;
      this.target_body_id = lm0.body_id;
    }

    setTarget(x, y, z, name = null, bodyId = null) {
      this.target_x = clamp(Number(x), -900.0, 3600.0);
      this.target_y = clamp(Number(y), -650.0, 650.0);
      this.target_z = clamp(Number(z), -1400.0, 1400.0);
      this.target_body_id = bodyId !== undefined ? bodyId : null;

      if (this.target_body_id === null) {
        for (const obj of this.objects) {
          const d = Math.hypot(
            this.target_x - obj.x,
            this.target_y - obj.y,
            this.target_z - obj.z
          );
          if (d <= obj.r + 16.0) {
            this.target_body_id = obj.id;
            break;
          }
        }
      }

      if (this.target_body_id !== null) {
        for (const obj of this.objects) {
          if (obj.id === this.target_body_id) {
            if (obj.r >= 24.0) {
              const dx = this.target_x - obj.x;
              const dy = this.target_y - obj.y;
              const dz = this.target_z - obj.z;
              const d = Math.hypot(dx, dy, dz) || 1.0;
              this.target_x = obj.x + (dx / d) * obj.r;
              this.target_y = obj.y + (dy / d) * obj.r;
              this.target_z = obj.z + (dz / d) * obj.r;
              if (!name) {
                const lat = Math.round((Math.asin(clamp(dy / d, -1.0, 1.0)) * 180.0) / Math.PI);
                const ns = lat >= 0 ? "N" : "S";
                name = `${obj.name} ${Math.abs(lat)}°${ns}`;
              }
            } else {
              this.target_x = obj.x;
              this.target_y = obj.y;
              this.target_z = obj.z;
              if (!name) name = obj.name;
            }
            break;
          }
        }
      }

      this.target_name =
        name ||
        `DEEP SPACE (${Math.trunc(this.target_x)}, ${Math.trunc(this.target_y)}, ${Math.trunc(this.target_z)})`;
    }

    moveObject(objId, x, y, z) {
      const nx = clamp(Number(x), -850.0, 3500.0);
      const ny = clamp(Number(y), -450.0, 450.0);
      const nz = clamp(Number(z), -1200.0, 1200.0);
      if (objId === "launch") {
        this.launch_x = nx;
        this.launch_y = ny;
        this.launch_z = nz;
        return;
      }

      for (const obj of this.objects) {
        if (obj.id === objId) {
          const dx = nx - obj.x;
          const dy = ny - obj.y;
          const dz = nz - obj.z;
          obj.x = nx;
          obj.y = ny;
          obj.z = nz;
          for (const lm of this.landmarks) {
            if (lm.body_id === objId) {
              lm.x = round2(obj.x + lm.nx * obj.r);
              lm.y = round2(obj.y + lm.ny * obj.r);
              lm.z = round2(obj.z + lm.nz * obj.r);
            }
          }
          if (this.target_body_id === objId) {
            this.target_x += dx;
            this.target_y += dy;
            this.target_z += dz;
          }
          return;
        }
      }
    }

    toDict() {
      return {
        launch_x: this.launch_x,
        launch_y: this.launch_y,
        launch_z: this.launch_z,
        objects: this.objects.map((o) => ({ ...o })),
        landmarks: this.landmarks.map((l) => ({ ...l })),
        target_x: this.target_x,
        target_y: this.target_y,
        target_z: this.target_z,
        target_name: this.target_name,
        target_body_id: this.target_body_id,
        bullseye_r: BULLSEYE_BASE_R,
      };
    }
  }

  function simulatePod(brain, config, recordFrames = false) {
    const tx = config.target_x;
    const ty = config.target_y;
    const tz = config.target_z;
    const targetBid = config.target_body_id;
    const bodies = config.objects;

    let targetBody = null;
    for (let i = 0; i < bodies.length; i++) {
      if (bodies[i].id === targetBid) {
        targetBody = bodies[i];
        break;
      }
    }

    const targetR = targetBody ? targetBody.r : 0.0;
    const captureR =
      targetR >= 24.0
        ? Math.max(BULLSEYE_BASE_R, targetR * 0.28)
        : Math.max(BULLSEYE_BASE_R, targetR * 1.25);

    const startDist = Math.hypot(
      tx - config.launch_x,
      ty - config.launch_y,
      tz - config.launch_z
    );

    const baseSpeed = clamp(140.0 + startDist * 0.23, 185.0, 720.0);
    const aggressiveSteerAccel = clamp(380.0 + startDist * 0.34, 460.0, 1350.0);
    const terminalRadius = clamp(155.0 + startDist * 0.14, 195.0, 460.0);

    let [vx, vy, vz] = brain.decideLaunch(baseSpeed);
    let x = config.launch_x;
    let y = config.launch_y;
    let z = config.launch_z;

    let fuel = 1.0;
    let enteredAtmo = false;
    let guidanceEver = false;
    let evadedObstacle = false;
    let peakHeat = 0.0;
    let status = "lost";
    let finalDist = 99999.0;
    let minDistToTarget = startDist;
    let hitObjectName = null;

    const frames = recordFrames ? [] : null;
    const sensors = new Float64Array(12);

    for (let step = 0; step < MAX_STEPS; step++) {
      const dTarget = Math.hypot(x - tx, y - ty, z - tz);
      if (dTarget < minDistToTarget) minDistToTarget = dTarget;

      let ax = 0.0, ay = 0.0, az = 0.0;
      let inAnyAtmo = false;
      let inTargetAtmo = false;
      let atmoDensity = 0.0;
      let crashedName = null;
      let landedTargetPlanet = false;
      let dockedBullseye = false;

      let nearObsDx = 0.0, nearObsDy = 0.0, nearObsDz = 0.0, nearObsDanger = 0.0;

      for (let i = 0; i < bodies.length; i++) {
        const b = bodies[i];
        const dx = x - b.x;
        const dy = y - b.y;
        const dz = z - b.z;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);

        // 1. Realistic Hill-Sphere 3D Newtonian Gravity
        const hillR = Math.max(b.r * 3.1, 165.0);
        if (b.gm > 0.0 && dist < hillR && dist > 0.5) {
          const ratio = dist / hillR;
          const taper = 1.0 - ratio * ratio;
          const effR = Math.max(dist, b.r * 0.92);
          const g = (b.gm / (effR * effR)) * taper;
          const invD = 1.0 / dist;
          ax -= dx * invD * g;
          ay -= dy * invD * g;
          az -= dz * invD * g;
        }

        // 2. Solid 3D Sphere Collision / Landing Check (ZERO CLIPPING!)
        if (b.id === targetBid) {
          if (b.atmo_r > 0.0 && dist <= b.atmo_r) {
            inAnyAtmo = true;
            inTargetAtmo = true;
            enteredAtmo = true;
            const altF = clamp((dist - b.r) / Math.max(1.0, b.atmo_r - b.r), 0.0, 1.0);
            const dens = Math.exp(-2.3 * altF);
            if (dens > atmoDensity) atmoDensity = dens;
          }

          if (b.r >= 24.0) {
            if (dist <= b.r + 1.5) {
              const invD = 1.0 / Math.max(dist, 1e-4);
              x = b.x + dx * invD * b.r;
              y = b.y + dy * invD * b.r;
              z = b.z + dz * invD * b.r;
              finalDist = Math.hypot(x - tx, y - ty, z - tz);
              if (finalDist < minDistToTarget) minDistToTarget = finalDist;
              landedTargetPlanet = true;
              break;
            }
            if (dTarget <= captureR && dist <= b.r + captureR * 0.65) {
              finalDist = dTarget;
              dockedBullseye = true;
              break;
            }
          } else {
            if (dist <= Math.max(b.r * 1.15, BULLSEYE_BASE_R)) {
              finalDist = dTarget;
              dockedBullseye = true;
              break;
            }
          }
        } else {
          if (dist <= b.r + 1.5) {
            crashedName = b.name;
            break;
          }

          const dangerR = b.r * 2.5 + 42.0;
          if (dist < dangerR) {
            const danger = clamp(1.0 - (dist - b.r) / Math.max(1.0, dangerR - b.r), 0.0, 1.0);
            if (danger > nearObsDanger) {
              nearObsDanger = danger;
              const invD = 1.0 / Math.max(dist, 1e-4);
              nearObsDx = dx * invD;
              nearObsDy = dy * invD;
              nearObsDz = dz * invD;
            }
          }

          if (b.atmo_r > 0.0 && dist <= b.atmo_r) {
            inAnyAtmo = true;
            const altF = clamp((dist - b.r) / Math.max(1.0, b.atmo_r - b.r), 0.0, 1.0);
            const dens = Math.exp(-2.5 * altF);
            if (dens > atmoDensity) atmoDensity = dens;
          }
        }
      }

      if (dockedBullseye) {
        status = "bullseye";
        if (recordFrames) {
          frames.push([round1(x), round1(y), round1(z), 1, 0.0, 0.0, 0.0, round1(vx), round1(vy), round1(vz), 0.0]);
        }
        break;
      }

      if (landedTargetPlanet) {
        status = finalDist <= captureR ? "bullseye" : "landed";
        if (recordFrames) {
          frames.push([round1(x), round1(y), round1(z), 1, 0.0, 0.0, 0.0, round1(vx), round1(vy), round1(vz), 0.0]);
        }
        break;
      }

      if (crashedName !== null) {
        status = "crashed_object";
        hitObjectName = crashedName;
        if (recordFrames) {
          frames.push([round1(x), round1(y), round1(z), 0, 0.0, 0.0, 0.0, round1(vx), round1(vy), round1(vz), 0.0]);
        }
        break;
      }

      if (targetBid === null && dTarget <= captureR) {
        finalDist = dTarget;
        status = "bullseye";
        if (recordFrames) {
          frames.push([round1(x), round1(y), round1(z), 1, 0.0, 0.0, 0.0, round1(vx), round1(vy), round1(vz), 0.0]);
        }
        break;
      }

      // 4. Atmospheric Drag & Real Hypersonic Re-entry Heating
      let heat = 0.0;
      const spdNow = Math.sqrt(vx * vx + vy * vy + vz * vz);
      if (inAnyAtmo) {
        const drag = ATMO_DRAG * atmoDensity * (0.45 + 0.55 * Math.min(2.2, spdNow / 260.0));
        ax -= drag * vx;
        ay -= drag * vy;
        az -= drag * vz;
        const spdRatio = spdNow / 285.0;
        const rawHeat = Math.sqrt(atmoDensity) * spdRatio * spdRatio * spdRatio;
        heat = clamp(rawHeat * 1.45, 0.0, 1.0);
        if (heat > peakHeat) peakHeat = heat;
      }

      // 5. Phase 2: RAPID AGGRESSIVE 3D COURSE CHANGING!
      const evading = nearObsDanger > 0.18;
      const terminal = inTargetAtmo || dTarget <= terminalRadius;
      const mode = evading && !inTargetAtmo ? 2 : terminal ? 1 : 0;

      let gx = 0.0, gy = 0.0, gz = 0.0;
      if (mode > 0) {
        guidanceEver = true;
        if (evading) evadedObstacle = true;

        const normS = Math.max(240.0, terminalRadius);
        const vNorm = Math.max(220.0, baseSpeed);
        sensors[0] = clamp((tx - x) / normS, -1.5, 1.5);
        sensors[1] = clamp((ty - y) / normS, -1.5, 1.5);
        sensors[2] = clamp((tz - z) / normS, -1.5, 1.5);
        sensors[3] = Math.min(2.0, dTarget / normS);
        sensors[4] = clamp(vx / vNorm, -1.5, 1.5);
        sensors[5] = clamp(vy / vNorm, -1.5, 1.5);
        sensors[6] = clamp(vz / vNorm, -1.5, 1.5);
        sensors[7] = nearObsDx;
        sensors[8] = nearObsDy;
        sensors[9] = nearObsDz;
        sensors[10] = nearObsDanger;
        sensors[11] = inTargetAtmo ? 1.0 : -1.0;

        if (fuel > 0.0) {
          const out = brain.decideGuidance(sensors);
          gx = out[0];
          gy = out[1];
          gz = out[2];
          const gmag = Math.sqrt(gx * gx + gy * gy + gz * gz);
          if (gmag > 1.0) {
            gx /= gmag;
            gy /= gmag;
            gz /= gmag;
          }

          const burst = evading || inTargetAtmo ? 1.35 : 1.0;
          ax += gx * aggressiveSteerAccel * burst;
          ay += gy * aggressiveSteerAccel * burst;
          az += gz * aggressiveSteerAccel * burst;

          fuel = Math.max(0.0, fuel - gmag * FUEL_BURN_RATE * DT);
        }
      }

      if (recordFrames && (step % 2 === 0 || mode > 0)) {
        frames.push([
          round1(x), round1(y), round1(z),
          mode,
          round2(gx), round2(gy), round2(gz),
          round1(vx), round1(vy), round1(vz),
          round2(heat),
        ]);
      }

      // 6. Integrate 3D orbital motion
      vx += ax * DT;
      vy += ay * DT;
      vz += az * DT;
      x += vx * DT;
      y += vy * DT;
      z += vz * DT;

      // 7. Escaped Solar System bounds
      if (x < -1400.0 || x > 4200.0 || Math.abs(y) > 1300.0 || Math.abs(z) > 2200.0) {
        status = "escaped";
        break;
      }
    }

    const landed = status === "landed" || status === "bullseye";
    const err = landed ? finalDist : minDistToTarget;
    const normD = err / Math.max(320.0, startDist);
    let fitness = Math.max(0.0, 1.3 - normD) * 780.0;

    if (guidanceEver) fitness += 200.0;
    if (enteredAtmo) fitness += 160.0;
    if (evadedObstacle && status !== "crashed_object") fitness += 110.0;

    fitness += 880.0 * Math.exp(-err / Math.max(110.0, startDist * 0.16));
    fitness += 640.0 * Math.exp(-err / Math.max(24.0, captureR * 1.1));

    if (status === "crashed_object") {
      fitness *= 0.40;
    } else if (status === "bullseye") {
      fitness += 520.0 + 40.0 * fuel;
    }

    fitness = Math.max(0.0, fitness);

    const result = {
      fitness: round2(fitness),
      status,
      bullseye: status === "bullseye",
      entered_atmo: enteredAtmo,
      evaded: evadedObstacle && status !== "crashed_object",
      peak_heat: round2(peakHeat),
      hit_object: hitObjectName,
      landing_dist: landed ? round1(finalDist) : null,
      min_dist: round1(err),
    };

    if (recordFrames) result.frames = frames;
    return result;
  }

  // ==========================================================================
  //  3D MOMENTUM-GUIDED ANTI-STALL NEUROEVOLUTION ENGINE (from evolution.py)
  // ==========================================================================
  class EvolutionManager {
    constructor(popSize = 8) {
      this.popSize = Math.max(6, popSize);
      this.config = new MissionConfig();
      this.reset(false);
    }

    reset(keepLayout = false) {
      if (!keepLayout) this.config = new MissionConfig();
      this.tries = 0;
      this.totalHits = 0;
      this.stagnation = 0;
      this.velYaw = 0.0;
      this.velPitch = 0.0;
      this.velSpeed = 0.0;
      this.bestEnteredGuidance = false;

      const [dyaw, dpitch] = this._directAngles();
      const sign = Math.random() < 0.5 ? -1.0 : 1.0;
      const rookie = new PodBrain(
        wrapAngle(dyaw + sign * randUniform(0.45, 1.15)),
        clamp(dpitch + randUniform(-0.35, 0.35), -1.0, 1.0),
        randUniform(0.70, 1.30)
      );
      this.bestBrain = rookie;
      const res0 = simulatePod(rookie, this.config, false);
      this.bestFitnessEver = res0.fitness;
      this.bestErrorEver = res0.min_dist;
      this.bestAimPct = this._errorToAim(this.bestErrorEver, res0.bullseye);
      this._buildNextSquad(this.bestErrorEver);
    }

    _directAngles() {
      const dx = this.config.target_x - this.config.launch_x;
      const dy = this.config.target_y - this.config.launch_y;
      const dz = this.config.target_z - this.config.launch_z;
      const horiz = Math.sqrt(dx * dx + dz * dz) || 1e-4;
      return [Math.atan2(dz, dx), Math.atan2(dy, horiz)];
    }

    setTarget(x, y, z, name = null, bodyId = null) {
      this.config.setTarget(x, y, z, name, bodyId);
      this._refreshBestAgainstConfig();
    }

    moveObject(objId, x, y, z) {
      this.config.moveObject(objId, x, y, z);
      this._refreshBestAgainstConfig();
    }

    _refreshBestAgainstConfig() {
      const res = simulatePod(this.bestBrain, this.config, false);
      this.bestFitnessEver = res.fitness;
      const err = res.landing_dist !== null ? res.landing_dist : res.min_dist;
      this.bestErrorEver = err;
      this.bestAimPct = this._errorToAim(err, res.bullseye);
      this.bestEnteredGuidance = Boolean(res.entered_atmo);
      this.stagnation = 0;
      this.velYaw = 0.0;
      this.velPitch = 0.0;
      this.velSpeed = 0.0;
      this._buildNextSquad(err);
    }

    _errorToAim(err, bullseye) {
      if (bullseye) return 100;
      const startDist = Math.hypot(
        this.config.target_x - this.config.launch_x,
        this.config.target_y - this.config.launch_y,
        this.config.target_z - this.config.launch_z
      );
      const scale = Math.max(210.0, startDist * 0.42);
      const pct = Math.round(100.0 * Math.exp(-Math.max(0.0, err - BULLSEYE_BASE_R) / scale));
      return clamp(pct, 0, 99);
    }

    getState() {
      return {
        tries: this.tries,
        aim_pct: this.bestAimPct,
        total_hits: this.totalHits,
        config: this.config.toDict(),
      };
    }

    trainStep(steps = 1, recordFrames = true) {
      const n = clamp(parseInt(steps, 10) || 1, 1, 40);
      let report = null;
      for (let i = 0; i < n; i++) {
        report = this._runOneTry(recordFrames && i === n - 1);
      }
      return report;
    }

    _runOneTry(recordFrames = true) {
      this.tries += 1;
      const scored = [];
      const results = [];

      for (let idx = 0; idx < this.population.length; idx++) {
        const res = simulatePod(this.population[idx], this.config, recordFrames);
        scored.push({ fit: res.fitness, idx, res });
        results.push(res);
      }

      scored.sort((a, b) => b.fit - a.fit);
      const best = scored[0];
      const winner = this.population[best.idx];

      if (best.fit > this.bestFitnessEver + 1.5) {
        const dYaw = wrapAngle(winner.yaw - this.bestBrain.yaw);
        const dPitch = winner.pitch - this.bestBrain.pitch;
        const dSpd = winner.speedMult - this.bestBrain.speedMult;
        this.velYaw = 0.50 * this.velYaw + 0.75 * dYaw;
        this.velPitch = 0.50 * this.velPitch + 0.75 * dPitch;
        this.velSpeed = 0.50 * this.velSpeed + 0.75 * dSpd;
        this.bestFitnessEver = best.fit;
        this.bestBrain = winner.clone();
        this.bestEnteredGuidance = Boolean(best.res.entered_atmo || best.res.min_dist < 260.0);
        this.stagnation = 0;
      } else {
        this.velYaw *= 0.4;
        this.velPitch *= 0.4;
        this.velSpeed *= 0.4;
        this.stagnation += 1;
      }

      const err = best.res.landing_dist !== null ? best.res.landing_dist : best.res.min_dist;
      if (err < this.bestErrorEver) this.bestErrorEver = err;

      let hitsThisTry = 0;
      for (const r of results) {
        if (r.bullseye) hitsThisTry += 1;
      }
      this.totalHits += hitsThisTry;
      const aimPct = this._errorToAim(err, best.res.bullseye);
      if (aimPct > this.bestAimPct) this.bestAimPct = aimPct;

      this._buildNextSquad(this.bestErrorEver);

      const payload = {
        mode: "train",
        tries: this.tries,
        best_idx: best.idx,
        aim_pct: aimPct,
        best_aim_pct: this.bestAimPct,
        best_error: round1(err),
        hits_this_try: hitsThisTry,
        total_hits: this.totalHits,
        best_status: best.res.status,
        config: this.config.toDict(),
      };
      if (recordFrames) payload.pods = results;
      return payload;
    }

    launchBest() {
      const res = simulatePod(this.bestBrain, this.config, true);
      const err = res.landing_dist !== null ? res.landing_dist : res.min_dist;
      const aimPct = this._errorToAim(err, res.bullseye);
      if (res.bullseye) this.totalHits += 1;
      return {
        mode: "launch",
        tries: this.tries,
        best_idx: 0,
        aim_pct: aimPct,
        best_aim_pct: Math.max(this.bestAimPct, aimPct),
        best_error: round1(err),
        hits_this_try: res.bullseye ? 1 : 0,
        total_hits: this.totalHits,
        best_status: res.status,
        config: this.config.toDict(),
        pods: [res],
      };
    }

    _buildNextSquad(bestErr) {
      const champ = this.bestBrain.clone();
      const squad = [champ];

      const startDist = Math.hypot(
        this.config.target_x - this.config.launch_x,
        this.config.target_y - this.config.launch_y,
        this.config.target_z - this.config.launch_z
      );
      const angScale = clamp(560.0 / Math.max(280.0, startDist), 0.18, 1.0);

      let fineAng, fineSpd, netStr;
      if (bestErr <= 45.0) {
        fineAng = 0.025 * angScale;
        fineSpd = 0.032;
        netStr = 0.18;
      } else if (bestErr <= 170.0) {
        fineAng = 0.060 * angScale;
        fineSpd = 0.060;
        netStr = 0.24;
      } else {
        fineAng = 0.115 * angScale;
        fineSpd = 0.095;
        netStr = 0.30;
      }

      // 1. Momentum continuation in 3D
      const m = champ.clone();
      if (
        Math.abs(this.velYaw) > 0.004 ||
        Math.abs(this.velPitch) > 0.004 ||
        Math.abs(this.velSpeed) > 0.004
      ) {
        m.yaw = wrapAngle(champ.yaw + this.velYaw * 1.25);
        m.pitch = clamp(champ.pitch + this.velPitch * 1.25, -1.25, 1.25);
        m.speedMult = clamp(champ.speedMult + this.velSpeed * 1.25, 0.45, 1.85);
        m.guidanceNet.mutate(0.22, netStr * 0.75);
      } else {
        m.mutate({
          yawStd: fineAng,
          pitchStd: fineAng * 0.75,
          speedStd: fineSpd,
          netRate: 0.25,
          netStrength: netStr,
        });
      }
      squad.push(m);

      // 2 & 3. Precision 3D directional bracketing
      const bracketScale =
        this.tries % 2 === 0 ? 0.55 : 1.35 + Math.min(2.0, this.stagnation * 0.35);
      const stepDir = fineAng * bracketScale;
      for (const sign of [1.0, -1.0]) {
        const b = champ.clone();
        if (this.tries % 3 === 0) {
          b.pitch = clamp(champ.pitch + sign * stepDir * 0.9, -1.25, 1.25);
          b.yaw = wrapAngle(champ.yaw + randGauss(0.0, fineAng * 0.5));
        } else {
          b.yaw = wrapAngle(champ.yaw + sign * stepDir);
          b.pitch = clamp(champ.pitch + randGauss(0.0, fineAng * 0.5), -1.25, 1.25);
        }
        b.speedMult = clamp(champ.speedMult + randGauss(0.0, fineSpd), 0.45, 1.85);
        b.guidanceNet.mutate(0.24, netStr * 0.9);
        squad.push(b);
      }

      // 4 & 5. Dedicated Aggressive Steering Neural-Network Optimizers
      for (const sc of [0.9, 1.75]) {
        const g = champ.clone();
        g.mutate({
          yawStd: fineAng * 0.35,
          pitchStd: fineAng * 0.35,
          speedStd: fineSpd * 0.45,
          netRate: 0.38,
          netStrength: netStr * sc,
        });
        squad.push(g);
      }

      // 6 & 7. 3D Anti-Stall Explorers
      const fanCycle = [0.07, 0.18, 0.34, 0.58, 0.90, 1.25];
      const fanRad = fanCycle[this.stagnation % fanCycle.length];
      const [dyaw, dpitch] = this._directAngles();

      const expA = champ.clone();
      const baseYaw = this.stagnation >= 2 ? dyaw : champ.yaw;
      const basePitch = this.stagnation >= 2 ? dpitch : champ.pitch;
      if (this.stagnation % 2 === 0) {
        expA.yaw = wrapAngle(baseYaw + fanRad * randUniform(0.8, 1.2));
        expA.pitch = clamp(basePitch + randUniform(-0.35, 0.35), -1.1, 1.1);
      } else {
        expA.yaw = wrapAngle(baseYaw + randUniform(-0.25, 0.25));
        expA.pitch = clamp(basePitch + fanRad * 0.75, -1.1, 1.1);
      }
      expA.speedMult = randUniform(0.75, 1.70);
      expA.guidanceNet.mutate(0.32, 0.30);
      squad.push(expA);

      let expB;
      if (this.stagnation >= 3 && this.bestEnteredGuidance && this.tries % 2 === 0) {
        expB = new PodBrain(
          wrapAngle(champ.yaw + randGauss(0.0, fineAng * 1.4)),
          clamp(champ.pitch + randGauss(0.0, fineAng * 1.2), -1.15, 1.15),
          clamp(champ.speedMult + randGauss(0.0, fineSpd), 0.45, 1.85)
        );
      } else {
        expB = champ.clone();
        if (this.stagnation % 2 === 0) {
          expB.yaw = wrapAngle(baseYaw - fanRad * randUniform(0.8, 1.2));
          expB.pitch = clamp(basePitch + randUniform(-0.35, 0.35), -1.1, 1.1);
        } else {
          expB.yaw = wrapAngle(baseYaw + randUniform(-0.25, 0.25));
          expB.pitch = clamp(basePitch - fanRad * 0.75, -1.1, 1.1);
        }
        expB.speedMult = randUniform(0.75, 1.70);
        expB.guidanceNet.mutate(0.32, 0.30);
      }
      squad.push(expB);

      this.population = squad.slice(0, this.popSize);
    }
  }

  const exported = {
    TinyMLP,
    PodBrain,
    MissionConfig,
    EvolutionManager,
    simulatePod,
    defaultCosmicBodies,
    build3DLandmarks,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = exported;
  }
  if (globalScope) {
    globalScope.OrbitalSim = exported;
  }
})(typeof window !== "undefined" ? window : typeof globalThis !== "undefined" ? globalThis : this);
