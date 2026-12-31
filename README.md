# 3D Solar System Rocket AI

An interactive, self-learning **3D Space-to-Planet Orbital Re-Entry & Navigation AI** with a **3D WebGL (Three.js) Solar System planetarium** that runs 24/7 directly in the browser on GitHub Pages (as well as 100% offline locally).

**Live Demo:** https://sigdelsarthak.github.io/solar-system-rocket-ai/

## How It Works
- **Phase 1 — 3D Deep-Space Launch (`brain.py`):** Evolves a 3D launch vector (`yaw`, `pitch`, `speed`) using directional momentum and anti-stall obstacle exploration across an 8-rocket squad.
- **Phase 2 — Rapid Aggressive 3D Course Changing (`physics.py`):** Every planet, moon, asteroid, satellite, comet, and black hole is a **solid 3D sphere** (zero clipping!). When approaching an obstacle or entering a planet's 3D atmosphere, a pure-Python **12 → 16 → 3 neural network** ignites high-G 3D lateral steering thrusters to aggressively swerve around obstacles and bank through hypersonic re-entry plasma onto the exact 3D surface landing zone.
- **Self-Improvement (`evolution.py`):** Starts off genuinely untrained and visibly learns across tries—dodging Luna, weaving through the 3D Asteroid Belt, and even curving around the far back side of 3D Earth to nail pinpoint landings.

## What's Inside (27 Interactive 3D Cosmic Objects)
- **All 8 Planets + Sun + Moons:** Blazing 3D Sun, Mercury, Venus, spinning 3D NASA Blue Marble Earth (with rotating 3D cloud deck & glowing atmosphere) + Luna, Mars, colossal banded Jupiter (Great Red Spot) + Europa, 3D ringed Saturn + Titan, Uranus, and Neptune.
- **Space Wonders & Hazards:** 8-rock 3D Asteroid Belt, ISS Station, James Webb Space Telescope (3D gold hex mirror + diamond sunshield), Hubble, Starlink Hub, Voyager 1, Comet Halley (3D ion tail), and Gargantua Black Hole (3D accretion disk).
- **Controls:**
  - **Left-Drag Space:** Orbit 360° in 3D &bull; **Scroll:** Zoom &bull; **Right-Drag / Shift-Drag:** Pan
  - **Drag Any Planet, Satellite, Asteroid, Black Hole, or Launch Pad** to build custom 3D obstacle courses
  - **🎯 SET TARGET:** Click directly onto **any 3D planet's surface** (even the dark far side!), landmark, satellite, comet, or open 3D space
  - **🚀 LAUNCH** (fires your best AI with cinematic HUD fade & 3D Chase Cam) &bull; **🧠 TRAIN** (watches the AI learn across tries, with **⚡ Fast** toggle)

## Run Locally (100% Offline)

Requires only Python 3 (`three.min.js` is bundled locally in `vendor/`):

```bash
python3 server.py
```

Then open **http://127.0.0.1:8765** in your browser.
