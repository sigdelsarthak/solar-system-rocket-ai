"""
brain.py - Hybrid Orbital Launch + Neural Guidance Brain.

Phase 1 (Deep-Space Orbital Injection):
  Uses direct, cleanly evolvable launch parameters (launch_angle, speed_mult)
  so evolution can smoothly sweep trajectories, follow winning momentum, and
  fan out around blocking planets/asteroids without getting trapped in neural
  weight plateaus.

Phase 2 (In-Atmosphere & Terminal Course Correction):
  Uses a pure-Python Neural Network (8 -> 12 -> 3) that reads live flight
  sensors (relative target vector, velocity, altitude, atmosphere flag, fuel)
  and fires 2D course-correction thrusters + aerodynamic glide control.
"""

import math
import random


def _tanh(x: float) -> float:
    if x > 12.0:
        return 1.0
    if x < -12.0:
        return -1.0
    return math.tanh(x)


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class TinyMLP:
    """Single-hidden-layer neural network built from plain Python lists."""

    def __init__(self, n_in: int, n_hidden: int, n_out: int):
        self.n_in = n_in
        self.n_hidden = n_hidden
        self.n_out = n_out

        s1 = math.sqrt(2.0 / (n_in + n_hidden))
        s2 = math.sqrt(2.0 / (n_hidden + n_out))

        self.w1 = [
            [random.gauss(0.0, s1) for _ in range(n_in)]
            for _ in range(n_hidden)
        ]
        self.b1 = [random.gauss(0.0, 0.2) for _ in range(n_hidden)]

        self.w2 = [
            [random.gauss(0.0, s2) for _ in range(n_hidden)]
            for _ in range(n_out)
        ]
        self.b2 = [random.gauss(0.0, 0.2) for _ in range(n_out)]

    def forward(self, inputs: list) -> list:
        hidden = []
        for j in range(self.n_hidden):
            row = self.w1[j]
            s = self.b1[j]
            for i in range(self.n_in):
                s += row[i] * inputs[i]
            hidden.append(_tanh(s))

        outputs = []
        for k in range(self.n_out):
            row = self.w2[k]
            s = self.b2[k]
            for j in range(self.n_hidden):
                s += row[j] * hidden[j]
            outputs.append(_tanh(s))

        return outputs

    def clone(self) -> "TinyMLP":
        copy = TinyMLP.__new__(TinyMLP)
        copy.n_in = self.n_in
        copy.n_hidden = self.n_hidden
        copy.n_out = self.n_out
        copy.w1 = [row[:] for row in self.w1]
        copy.b1 = self.b1[:]
        copy.w2 = [row[:] for row in self.w2]
        copy.b2 = self.b2[:]
        return copy

    def mutate(self, rate: float = 0.25, strength: float = 0.14) -> None:
        for row in self.w1:
            for i in range(len(row)):
                if random.random() < rate:
                    row[i] += random.gauss(0.0, strength)
        for i in range(len(self.b1)):
            if random.random() < rate:
                self.b1[i] += random.gauss(0.0, strength)

        for row in self.w2:
            for i in range(len(row)):
                if random.random() < rate:
                    row[i] += random.gauss(0.0, strength)
        for i in range(len(self.b2)):
            if random.random() < rate:
                self.b2[i] += random.gauss(0.0, strength)


class PodBrain:
    """Two-phase spacecraft brain: evolvable orbital launch + neural guidance."""

    def __init__(self, launch_angle: float = None, speed_mult: float = None):
        # Phase 1: Direct orbital launch vector (clean, smooth, never plateaus!)
        self.launch_angle = (
            wrap_angle(launch_angle)
            if launch_angle is not None
            else random.uniform(-math.pi, math.pi)
        )
        self.speed_mult = (
            max(0.42, min(1.75, speed_mult))
            if speed_mult is not None
            else random.uniform(0.65, 1.35)
        )
        # Phase 2: In-atmosphere / terminal 2D neural guidance network
        self.guidance_net = TinyMLP(8, 12, 3)

    def decide_launch(self, mission_inputs: list, base_speed: float) -> tuple:
        """Return (launch_angle_rad, launch_speed) in full 360 degrees."""
        return self.launch_angle, max(320.0, base_speed * self.speed_mult)

    def decide_guidance(self, sensor_inputs: list) -> tuple:
        """Return (thrust_x [-1..1], thrust_y [-1..1], glide_brake [0..1])."""
        out = self.guidance_net.forward(sensor_inputs)
        return out[0], out[1], 0.5 * (out[2] + 1.0)

    def clone(self) -> "PodBrain":
        copy = PodBrain.__new__(PodBrain)
        copy.launch_angle = self.launch_angle
        copy.speed_mult = self.speed_mult
        copy.guidance_net = self.guidance_net.clone()
        return copy

    def mutate(
        self,
        angle_std: float = 0.14,
        speed_std: float = 0.10,
        net_rate: float = 0.25,
        net_strength: float = 0.14,
    ) -> None:
        self.launch_angle = wrap_angle(self.launch_angle + random.gauss(0.0, angle_std))
        self.speed_mult = max(0.42, min(1.75, self.speed_mult + random.gauss(0.0, speed_std)))
        self.guidance_net.mutate(rate=net_rate, strength=net_strength)
