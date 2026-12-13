# Solar System Rocket AI

An interactive, self-learning **Space-to-Planet Orbital Re-Entry & Navigation AI** built in pure Python (zero external dependencies) with a full-screen 60 FPS HTML5 Canvas Solar System sandbox.

## How It Works
- **Phase 1 — Deep-Space Launch (`brain.py`):** A neural network chooses the initial 360° orbital launch angle and speed from the Launch Pad. In space, the rocket coasts purely under real inverse-square gravity from planets, moons, asteroids, and a black hole.
- **Phase 2 — Atmospheric Re-Entry & Course Correction (`physics.py`):** When the spacecraft enters a planet's atmosphere (or approaches a satellite/space target), active 2D guidance thrusters and aerodynamic glide braking kick in to curve the flight path through hypersonic re-entry plasma and land on the target.
- **Self-Improvement (`evolution.py`):** Every try evaluates rockets, keeps the best brain, and mutates offspring so the AI visibly improves from wild early misses to pinpoint bullseyes across dozens of tries.

## What's Inside (`12,000 × 7,500` Solar System)
- **All 8 Planets + Sun + Moons:** Sun, Mercury, Venus, Earth (with 8 clickable bases, rotating clouds, and nightside city lights) & Luna, Mars (Olympus Mons & Jezero Crater), Jupiter (with Great Red Spot) & Europa, ringed Saturn & Titan, Uranus, and Neptune.
- **Space Objects & Hazards:** 8-rock Asteroid Belt, ISS, James Webb Space Telescope, Hubble, Starlink Hub, Voyager 1, Comet Halley, and Gargantua Black Hole.
- **Fully Interactive:**
  - **🚀 LAUNCH** — Fires your AI's current best rocket (HUD smoothly fades out while flying).
  - **🧠 TRAIN** — Trains the AI across tries (with an optional **⚡ Fast** speed toggle).
  - **🎯 SET TARGET** — Point and click **anywhere** in the Solar System (inside any planet, landmark, moon, satellite, comet, black hole, or deep space).
  - **Drag** any planet, moon, satellite, asteroid, black hole, or the Launch Pad to build custom obstacle courses.
  - **Scroll / Pinch** or use the right-side camera bar to zoom across the Solar System and jump between planets.

## Run Locally

Requires only Python 3 (no `pip install` needed):

```bash
python3 server.py
```

Then open **http://127.0.0.1:8765** in your browser.
