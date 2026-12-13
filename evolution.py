"""
evolution.py - Anti-Stall, Momentum-Guided Neuroevolution for the Solar System AI.

Every training try evaluates an 8-rocket squad with distinct roles:
  - Champion reference (guarantees progress never goes backwards)
  - Momentum continuation (keeps pushing in the winning direction!)
  - Precision bracketing (+ / - fine angle, speed & guidance-net tuning)
  - In-atmosphere neural guidance optimizers
  - Anti-stall obstacle-bypass explorers that systematically fan out across
    wide angles around blocking planets, moons, and asteroids whenever progress
    pauses for even 2 tries—preventing the AI from ever freezing on one curve.
"""

import math
import random
from brain import PodBrain, wrap_angle
from physics import MissionConfig, simulate_pod, BULLSEYE_RADIUS


class EvolutionManager:
    def __init__(self, pop_size: int = 8):
        self.pop_size = max(6, pop_size)
        self.config = MissionConfig()
        self.reset()

    def reset(self, keep_layout: bool = False) -> None:
        if not keep_layout:
            self.config = MissionConfig()
        self.tries = 0
        self.total_hits = 0
        self.stagnation = 0
        self.vel_angle = 0.0
        self.vel_speed = 0.0
        self.best_entered_guidance = False

        # Start with a genuinely untrained rookie pointing well off-target
        # so the user always watches it miss at first and visibly learn!
        direct_ang = math.atan2(
            self.config.target_y - self.config.launch_y,
            self.config.target_x - self.config.launch_x,
        )
        offset = random.choice([-1.0, 1.0]) * random.uniform(0.55, 1.35)
        rookie = PodBrain(
            launch_angle=wrap_angle(direct_ang + offset),
            speed_mult=random.uniform(0.65, 1.30),
        )
        self.best_brain = rookie
        res0 = simulate_pod(rookie, self.config, record_frames=False)
        self.best_fitness_ever = res0["fitness"]
        self.best_error_ever = res0["min_dist"]
        self.best_aim_pct = self._error_to_aim(self.best_error_ever, res0["bullseye"])
        self._build_next_squad(self.best_error_ever)

    def set_target(self, x: float, y: float, name: str = None, body_id: str = None) -> None:
        self.config.set_target(x, y, name=name, body_id=body_id)
        self._refresh_best_against_config()

    def move_object(self, obj_id: str, x: float, y: float) -> None:
        self.config.move_object(obj_id, x, y)
        self._refresh_best_against_config()

    def _refresh_best_against_config(self) -> None:
        res = simulate_pod(self.best_brain, self.config, record_frames=False)
        self.best_fitness_ever = res["fitness"]
        err = res["landing_dist"] if res["landing_dist"] is not None else res["min_dist"]
        self.best_error_ever = err
        self.best_aim_pct = self._error_to_aim(err, res["bullseye"])
        self.best_entered_guidance = bool(res["entered_atmo"])
        self.stagnation = 0
        self.vel_angle = 0.0
        self.vel_speed = 0.0
        self._build_next_squad(err)

    def _error_to_aim(self, err_px: float, bullseye: bool) -> int:
        if bullseye:
            return 100
        start_dist = math.hypot(
            self.config.target_x - self.config.launch_x,
            self.config.target_y - self.config.launch_y,
        )
        scale = max(550.0, start_dist * 0.42)
        pct = int(round(100.0 * math.exp(-max(0.0, err_px - BULLSEYE_RADIUS) / scale)))
        return max(0, min(99, pct))

    def train_step(self, steps: int = 1, record_frames: bool = True) -> dict:
        n = max(1, min(40, int(steps)))
        report = None
        for i in range(n):
            report = self._run_one_try(record_frames=(record_frames and i == n - 1))
        return report

    def _run_one_try(self, record_frames: bool = True) -> dict:
        self.tries += 1
        scored = []
        results = []

        for idx, brain in enumerate(self.population):
            res = simulate_pod(brain, self.config, record_frames=record_frames)
            scored.append((res["fitness"], idx, res))
            results.append(res)

        scored.sort(key=lambda item: item[0], reverse=True)
        best_fit, best_idx, best_res = scored[0]
        winner_brain = self.population[best_idx]

        # Track winning directional momentum when a new champion emerges!
        if best_fit > self.best_fitness_ever + 1.5:
            d_ang = wrap_angle(winner_brain.launch_angle - self.best_brain.launch_angle)
            d_spd = winner_brain.speed_mult - self.best_brain.speed_mult
            self.vel_angle = 0.55 * self.vel_angle + 0.75 * d_ang
            self.vel_speed = 0.55 * self.vel_speed + 0.75 * d_spd
            self.best_fitness_ever = best_fit
            self.best_brain = winner_brain.clone()
            self.best_entered_guidance = bool(best_res["entered_atmo"] or best_res["min_dist"] < 650.0)
            self.stagnation = 0
        else:
            # Decay momentum and increment stagnation to trigger wider anti-stall sweeps
            self.vel_angle *= 0.4
            self.vel_speed *= 0.4
            self.stagnation += 1

        err = best_res["landing_dist"] if best_res["landing_dist"] is not None else best_res["min_dist"]
        if err < self.best_error_ever:
            self.best_error_ever = err

        hits_this_try = sum(1 for r in results if r["bullseye"])
        self.total_hits += hits_this_try
        aim_pct = self._error_to_aim(err, best_res["bullseye"])
        if aim_pct > self.best_aim_pct:
            self.best_aim_pct = aim_pct

        # Build the next diverse, anti-stall squad
        self._build_next_squad(self.best_error_ever)

        payload = {
            "mode": "train",
            "tries": self.tries,
            "best_idx": best_idx,
            "aim_pct": aim_pct,
            "best_aim_pct": self.best_aim_pct,
            "best_error_px": round(err, 1),
            "hits_this_try": hits_this_try,
            "total_hits": self.total_hits,
            "best_status": best_res["status"],
            "config": self.config.to_dict(),
        }
        if record_frames:
            payload["pods"] = results
        return payload

    def launch_best(self) -> dict:
        res = simulate_pod(self.best_brain, self.config, record_frames=True)
        err = res["landing_dist"] if res["landing_dist"] is not None else res["min_dist"]
        aim_pct = self._error_to_aim(err, res["bullseye"])
        if res["bullseye"]:
            self.total_hits += 1
        return {
            "mode": "launch",
            "tries": self.tries,
            "best_idx": 0,
            "aim_pct": aim_pct,
            "best_aim_pct": max(self.best_aim_pct, aim_pct),
            "best_error_px": round(err, 1),
            "hits_this_try": 1 if res["bullseye"] else 0,
            "total_hits": self.total_hits,
            "best_status": res["status"],
            "config": self.config.to_dict(),
            "pods": [res],
        }

    def _build_next_squad(self, best_err: float) -> None:
        """
        Construct an intelligent 8-rocket squad that ALWAYS visibly explores
        new trajectories and breaks out of obstacle shadows automatically.
        """
        champ = self.best_brain.clone()
        squad = [champ]

        # Scale angular step with distance to target (trigonometry: at 9,000 px
        # even 0.02 rad moves the impact point by 180 px!)
        start_dist = math.hypot(
            self.config.target_x - self.config.launch_x,
            self.config.target_y - self.config.launch_y,
        )
        ang_scale = max(0.18, min(1.0, 1800.0 / max(900.0, start_dist)))

        if best_err <= 120.0:
            fine_ang, fine_spd = 0.024 * ang_scale, 0.032
            net_str = 0.14
        elif best_err <= 480.0:
            fine_ang, fine_spd = 0.055 * ang_scale, 0.060
            net_str = 0.18
        else:
            fine_ang, fine_spd = 0.105 * ang_scale, 0.095
            net_str = 0.22

        # 1. Momentum continuation (keeps sweeping in the direction that just improved!)
        m_child = champ.clone()
        if abs(self.vel_angle) > 0.004 or abs(self.vel_speed) > 0.004:
            m_child.launch_angle = wrap_angle(champ.launch_angle + self.vel_angle * 1.25)
            m_child.speed_mult = max(0.42, min(1.75, champ.speed_mult + self.vel_speed * 1.25))
            m_child.guidance_net.mutate(rate=0.18, strength=net_str * 0.7)
        else:
            m_child.mutate(angle_std=fine_ang, speed_std=fine_spd, net_rate=0.22, net_strength=net_str)
        squad.append(m_child)

        # 2 & 3. Symmetric + / - directional bracketing around champion angle
        # Alternates tight thread-the-needle precision with medium sweeps
        bracket_scale = 0.55 if (self.tries % 2 == 0) else (1.35 + min(2.0, self.stagnation * 0.35))
        step_dir = fine_ang * bracket_scale
        for sign in (+1.0, -1.0):
            b = champ.clone()
            b.launch_angle = wrap_angle(champ.launch_angle + sign * step_dir)
            b.speed_mult = max(0.42, min(1.75, champ.speed_mult + random.gauss(0.0, fine_spd)))
            b.guidance_net.mutate(rate=0.22, strength=net_str * 0.9)
            squad.append(b)

        # 4 & 5. Dedicated In-Atmosphere Neural Guidance tuning (keeps launch near-optimal,
        # evolves sharper mid-air steering curves!)
        for scale in (0.9, 1.6):
            g_child = champ.clone()
            g_child.mutate(
                angle_std=fine_ang * 0.35,
                speed_std=fine_spd * 0.45,
                net_rate=0.35,
                net_strength=net_str * scale,
            )
            squad.append(g_child)

        # 6 & 7. Anti-Stall Obstacle-Bypass Explorers:
        # Continuously cycle across small, medium, and wide arcs on BOTH sides of
        # the target bearing so it ALWAYS finds a clean slingshot around any obstacle!
        fan_cycle = [0.06, 0.16, 0.30, 0.50, 0.78, 1.15]
        fan_rad = fan_cycle[self.stagnation % len(fan_cycle)]
        direct_ang = math.atan2(
            self.config.target_y - self.config.launch_y,
            self.config.target_x - self.config.launch_x,
        )

        # Explorer A: sweeps +side of direct target bearing (or champion when improving)
        exp_a = champ.clone()
        base_a = direct_ang if self.stagnation >= 2 else champ.launch_angle
        exp_a.launch_angle = wrap_angle(base_a + fan_rad * random.uniform(0.8, 1.2))
        exp_a.speed_mult = random.uniform(0.75, 1.65)
        exp_a.guidance_net.mutate(rate=0.30, strength=0.25)
        squad.append(exp_a)

        # Explorer B: if already entering target's atmosphere/terminal zone and stalled,
        # try a fresh neural guidance brain on the winning launch angle to curve onto target!
        if self.stagnation >= 4 and self.best_entered_guidance and (self.tries % 2 == 0):
            exp_b = PodBrain(
                launch_angle=wrap_angle(champ.launch_angle + random.gauss(0.0, fine_ang * 1.4)),
                speed_mult=max(0.42, min(1.75, champ.speed_mult + random.gauss(0.0, fine_spd))),
            )
        else:
            exp_b = champ.clone()
            base_b = direct_ang if self.stagnation >= 2 else champ.launch_angle
            exp_b.launch_angle = wrap_angle(base_b - fan_rad * random.uniform(0.8, 1.2))
            exp_b.speed_mult = random.uniform(0.75, 1.65)
            exp_b.guidance_net.mutate(rate=0.30, strength=0.25)
        squad.append(exp_b)

        self.population = squad[: self.pop_size]
