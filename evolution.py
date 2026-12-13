"""
evolution.py - 3D Momentum-Guided Anti-Stall Neuroevolution Engine.

Evolves 3D launch vectors (yaw, pitch, speed) + aggressive 3D steering neural
networks across an 8-rocket squad per try, with:
  - Winning 3D momentum continuation (yaw, pitch, speed)
  - Distance-scaled 3D angular precision bracketing
  - Dedicated high-G steering neural-network tuning
  - Cycling 3D anti-stall obstacle-bypass fan (explores LEFT, RIGHT, UP OVER,
    and DOWN UNDER any blocking planet, moon, asteroid, or satellite!)
"""

import math
import random
from brain import PodBrain, wrap_angle
from physics import MissionConfig, simulate_pod, BULLSEYE_BASE_R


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
        self.vel_yaw = 0.0
        self.vel_pitch = 0.0
        self.vel_speed = 0.0
        self.best_entered_guidance = False

        # Start with an untrained rookie pointing noticeably off-target
        dyaw, dpitch = self._direct_angles()
        rookie = PodBrain(
            yaw=wrap_angle(dyaw + random.choice([-1.0, 1.0]) * random.uniform(0.45, 1.15)),
            pitch=max(-1.0, min(1.0, dpitch + random.uniform(-0.35, 0.35))),
            speed_mult=random.uniform(0.70, 1.30),
        )
        self.best_brain = rookie
        res0 = simulate_pod(rookie, self.config, record_frames=False)
        self.best_fitness_ever = res0["fitness"]
        self.best_error_ever = res0["min_dist"]
        self.best_aim_pct = self._error_to_aim(self.best_error_ever, res0["bullseye"])
        self._build_next_squad(self.best_error_ever)

    def _direct_angles(self) -> tuple:
        dx = self.config.target_x - self.config.launch_x
        dy = self.config.target_y - self.config.launch_y
        dz = self.config.target_z - self.config.launch_z
        horiz = math.sqrt(dx * dx + dz * dz) or 1e-4
        return math.atan2(dz, dx), math.atan2(dy, horiz)

    def set_target(self, x: float, y: float, z: float, name: str = None, body_id: str = None) -> None:
        self.config.set_target(x, y, z, name=name, body_id=body_id)
        self._refresh_best_against_config()

    def move_object(self, obj_id: str, x: float, y: float, z: float) -> None:
        self.config.move_object(obj_id, x, y, z)
        self._refresh_best_against_config()

    def _refresh_best_against_config(self) -> None:
        res = simulate_pod(self.best_brain, self.config, record_frames=False)
        self.best_fitness_ever = res["fitness"]
        err = res["landing_dist"] if res["landing_dist"] is not None else res["min_dist"]
        self.best_error_ever = err
        self.best_aim_pct = self._error_to_aim(err, res["bullseye"])
        self.best_entered_guidance = bool(res["entered_atmo"])
        self.stagnation = 0
        self.vel_yaw = 0.0
        self.vel_pitch = 0.0
        self.vel_speed = 0.0
        self._build_next_squad(err)

    def _error_to_aim(self, err: float, bullseye: bool) -> int:
        if bullseye:
            return 100
        start_dist = math.sqrt(
            (self.config.target_x - self.config.launch_x) ** 2
            + (self.config.target_y - self.config.launch_y) ** 2
            + (self.config.target_z - self.config.launch_z) ** 2
        )
        scale = max(210.0, start_dist * 0.42)
        pct = int(round(100.0 * math.exp(-max(0.0, err - BULLSEYE_BASE_R) / scale)))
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
        winner = self.population[best_idx]

        if best_fit > self.best_fitness_ever + 1.5:
            d_yaw = wrap_angle(winner.yaw - self.best_brain.yaw)
            d_pitch = winner.pitch - self.best_brain.pitch
            d_spd = winner.speed_mult - self.best_brain.speed_mult
            self.vel_yaw = 0.50 * self.vel_yaw + 0.75 * d_yaw
            self.vel_pitch = 0.50 * self.vel_pitch + 0.75 * d_pitch
            self.vel_speed = 0.50 * self.vel_speed + 0.75 * d_spd
            self.best_fitness_ever = best_fit
            self.best_brain = winner.clone()
            self.best_entered_guidance = bool(best_res["entered_atmo"] or best_res["min_dist"] < 260.0)
            self.stagnation = 0
        else:
            self.vel_yaw *= 0.4
            self.vel_pitch *= 0.4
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

        self._build_next_squad(self.best_error_ever)

        payload = {
            "mode": "train",
            "tries": self.tries,
            "best_idx": best_idx,
            "aim_pct": aim_pct,
            "best_aim_pct": self.best_aim_pct,
            "best_error": round(err, 1),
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
            "best_error": round(err, 1),
            "hits_this_try": 1 if res["bullseye"] else 0,
            "total_hits": self.total_hits,
            "best_status": res["status"],
            "config": self.config.to_dict(),
            "pods": [res],
        }

    def _build_next_squad(self, best_err: float) -> None:
        champ = self.best_brain.clone()
        squad = [champ]

        start_dist = math.sqrt(
            (self.config.target_x - self.config.launch_x) ** 2
            + (self.config.target_y - self.config.launch_y) ** 2
            + (self.config.target_z - self.config.launch_z) ** 2
        )
        ang_scale = max(0.18, min(1.0, 560.0 / max(280.0, start_dist)))

        if best_err <= 45.0:
            fine_ang, fine_spd = 0.025 * ang_scale, 0.032
            net_str = 0.18
        elif best_err <= 170.0:
            fine_ang, fine_spd = 0.060 * ang_scale, 0.060
            net_str = 0.24
        else:
            fine_ang, fine_spd = 0.115 * ang_scale, 0.095
            net_str = 0.30

        # 1. Momentum continuation in 3D (yaw, pitch, speed)
        m = champ.clone()
        if abs(self.vel_yaw) > 0.004 or abs(self.vel_pitch) > 0.004 or abs(self.vel_speed) > 0.004:
            m.yaw = wrap_angle(champ.yaw + self.vel_yaw * 1.25)
            m.pitch = max(-1.25, min(1.25, champ.pitch + self.vel_pitch * 1.25))
            m.speed_mult = max(0.45, min(1.85, champ.speed_mult + self.vel_speed * 1.25))
            m.guidance_net.mutate(rate=0.22, strength=net_str * 0.75)
        else:
            m.mutate(yaw_std=fine_ang, pitch_std=fine_ang * 0.75, speed_std=fine_spd, net_rate=0.25, net_strength=net_str)
        squad.append(m)

        # 2 & 3. Precision 3D directional bracketing (alternates yaw vs pitch!)
        bracket_scale = 0.55 if (self.tries % 2 == 0) else (1.35 + min(2.0, self.stagnation * 0.35))
        step_dir = fine_ang * bracket_scale
        for sign in (+1.0, -1.0):
            b = champ.clone()
            if self.tries % 3 == 0:
                b.pitch = max(-1.25, min(1.25, champ.pitch + sign * step_dir * 0.9))
                b.yaw = wrap_angle(champ.yaw + random.gauss(0.0, fine_ang * 0.5))
            else:
                b.yaw = wrap_angle(champ.yaw + sign * step_dir)
                b.pitch = max(-1.25, min(1.25, champ.pitch + random.gauss(0.0, fine_ang * 0.5)))
            b.speed_mult = max(0.45, min(1.85, champ.speed_mult + random.gauss(0.0, fine_spd)))
            b.guidance_net.mutate(rate=0.24, strength=net_str * 0.9)
            squad.append(b)

        # 4 & 5. Dedicated Aggressive Steering Neural-Network Optimizers
        for sc in (0.9, 1.75):
            g = champ.clone()
            g.mutate(
                yaw_std=fine_ang * 0.35,
                pitch_std=fine_ang * 0.35,
                speed_std=fine_spd * 0.45,
                net_rate=0.38,
                net_strength=net_str * sc,
            )
            squad.append(g)

        # 6 & 7. 3D Anti-Stall Explorers (sweep LEFT, RIGHT, UP OVER, DOWN UNDER obstacles!)
        fan_cycle = [0.07, 0.18, 0.34, 0.58, 0.90, 1.25]
        fan_rad = fan_cycle[self.stagnation % len(fan_cycle)]
        dyaw, dpitch = self._direct_angles()

        exp_a = champ.clone()
        base_yaw = dyaw if self.stagnation >= 2 else champ.yaw
        base_pitch = dpitch if self.stagnation >= 2 else champ.pitch
        # Sweep sideways OR over the top of a blocking planet!
        if self.stagnation % 2 == 0:
            exp_a.yaw = wrap_angle(base_yaw + fan_rad * random.uniform(0.8, 1.2))
            exp_a.pitch = max(-1.1, min(1.1, base_pitch + random.uniform(-0.35, 0.35)))
        else:
            exp_a.yaw = wrap_angle(base_yaw + random.uniform(-0.25, 0.25))
            exp_a.pitch = max(-1.1, min(1.1, base_pitch + fan_rad * 0.75))
        exp_a.speed_mult = random.uniform(0.75, 1.70)
        exp_a.guidance_net.mutate(rate=0.32, strength=0.30)
        squad.append(exp_a)

        # Explorer B: fresh steering brain when already reaching target atmosphere, else opposite 3D arc!
        if self.stagnation >= 3 and self.best_entered_guidance and (self.tries % 2 == 0):
            exp_b = PodBrain(
                yaw=wrap_angle(champ.yaw + random.gauss(0.0, fine_ang * 1.4)),
                pitch=max(-1.15, min(1.15, champ.pitch + random.gauss(0.0, fine_ang * 1.2))),
                speed_mult=max(0.45, min(1.85, champ.speed_mult + random.gauss(0.0, fine_spd))),
            )
        else:
            exp_b = champ.clone()
            if self.stagnation % 2 == 0:
                exp_b.yaw = wrap_angle(base_yaw - fan_rad * random.uniform(0.8, 1.2))
                exp_b.pitch = max(-1.1, min(1.1, base_pitch + random.uniform(-0.35, 0.35)))
            else:
                exp_b.yaw = wrap_angle(base_yaw + random.uniform(-0.25, 0.25))
                exp_b.pitch = max(-1.1, min(1.1, base_pitch - fan_rad * 0.75))
            exp_b.speed_mult = random.uniform(0.75, 1.70)
            exp_b.guidance_net.mutate(rate=0.32, strength=0.30)
        squad.append(exp_b)

        self.population = squad[: self.pop_size]
