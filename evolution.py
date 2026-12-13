"""
evolution.py - Gradual Self-Learning Manager for the Full Solar System Sandbox.

Handles interplanetary targets anywhere in the 12,000 x 7,500 Solar System,
including all 8 planets, Moon, Asteroid Belt, ISS, JWST, Comet Halley, and
Black Hole Gargantua.
"""

import math
from brain import PodBrain
from physics import MissionConfig, simulate_pod, BULLSEYE_RADIUS


class EvolutionManager:
    def __init__(self, pop_size: int = 3):
        self.pop_size = pop_size
        self.config = MissionConfig()
        self.reset()

    def reset(self, keep_layout: bool = False) -> None:
        if not keep_layout:
            self.config = MissionConfig()
        self.tries = 0
        self.total_hits = 0
        self.stagnation = 0

        # Start with a genuinely untrained rookie brain aiming off-target
        base = PodBrain()
        for _ in range(25):
            r = simulate_pod(base, self.config, record_frames=False)
            if not r["bullseye"] and r["min_dist"] > 500.0:
                break
            base = PodBrain()

        self.population = [base.clone()]
        for _ in range(self.pop_size - 1):
            b = base.clone()
            b.mutate(rate=0.14, strength=0.035)
            self.population.append(b)

        self.best_brain = self.population[0].clone()
        self.best_fitness_ever = -1.0
        self.best_error_ever = 99999.0
        self.best_aim_pct = 0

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
        self.stagnation = 0
        self.population = [self.best_brain.clone()]
        for _ in range(self.pop_size - 1):
            b = self.best_brain.clone()
            b.mutate(rate=0.18, strength=0.06)
            self.population.append(b)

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

        if best_fit > self.best_fitness_ever + 1.0:
            self.best_fitness_ever = best_fit
            self.best_brain = self.population[best_idx].clone()
            self.stagnation = 0
        else:
            self.stagnation += 1

        err = best_res["landing_dist"] if best_res["landing_dist"] is not None else best_res["min_dist"]
        if err < self.best_error_ever:
            self.best_error_ever = err

        hits_this_try = sum(1 for r in results if r["bullseye"])
        self.total_hits += hits_this_try
        aim_pct = self._error_to_aim(err, best_res["bullseye"])
        if aim_pct > self.best_aim_pct:
            self.best_aim_pct = aim_pct

        self._evolve_slowly(err)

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

    def _evolve_slowly(self, best_err: float) -> None:
        champ = self.best_brain.clone()
        next_pop = [champ]

        boost = 1.0 + min(5.5, max(0, self.stagnation - 5) * 0.35)
        if best_err <= 130.0:
            small_step = 0.016 * boost
            med_step = 0.034 * boost
        elif best_err <= 500.0:
            small_step = 0.026 * boost
            med_step = 0.055 * boost
        else:
            small_step = 0.040 * boost
            med_step = 0.080 * boost

        while len(next_pop) < self.pop_size:
            child = champ.clone()
            if len(next_pop) == 1:
                child.mutate(rate=0.14, strength=small_step)
            else:
                child.mutate(rate=0.22, strength=med_step)
            next_pop.append(child)

        self.population = next_pop
