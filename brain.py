"""
brain.py - True 3D Hybrid Orbital Launch + Aggressive Neural Guidance Brain.

Phase 1 (3D Deep-Space Launch):
  Direct evolvable 3D spherical launch parameters:
    - yaw (-pi..pi): horizontal direction in the XZ Solar System plane
    - pitch (-1.25..1.25): vertical inclination (arc UP OVER or UNDER planets!)
    - speed_mult (0.45..1.85): orbital injection energy

Phase 2 (Rapid Aggressive 3D Course Correction & Obstacle Evasion):
  Pure-Python Neural Network (12 -> 16 -> 3) reading live 3D target vector,
  3D velocity, nearest-obstacle danger vector, and atmosphere state to fire
  high-G 3D lateral steering burns (gx, gy, gz) that violently curve around
  planets/asteroids and bank sharply onto the exact 3D landing zone.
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
    """Single-hidden-layer neural network in pure Python."""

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
        self.b1 = [random.gauss(0.0, 0.22) for _ in range(n_hidden)]

        self.w2 = [
            [random.gauss(0.0, s2) for _ in range(n_hidden)]
            for _ in range(n_out)
        ]
        self.b2 = [random.gauss(0.0, 0.22) for _ in range(n_out)]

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

    def mutate(self, rate: float = 0.28, strength: float = 0.20) -> None:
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
    """True 3D spacecraft brain: 3D orbital launch + aggressive 3D steering network."""

    def __init__(self, yaw: float = None, pitch: float = None, speed_mult: float = None):
        self.yaw = wrap_angle(yaw) if yaw is not None else random.uniform(-math.pi, math.pi)
        self.pitch = (
            max(-1.25, min(1.25, pitch))
            if pitch is not None
            else random.uniform(-0.45, 0.45)
        )
        self.speed_mult = (
            max(0.45, min(1.85, speed_mult))
            if speed_mult is not None
            else random.uniform(0.75, 1.35)
        )
        # 12 live 3D sensors -> 16 hidden -> 3D aggressive thrust vector (gx, gy, gz)
        self.guidance_net = TinyMLP(12, 16, 3)

    def decide_launch(self, base_speed: float) -> tuple:
        """Return 3D initial velocity vector (vx, vy, vz)."""
        spd = max(90.0, base_speed * self.speed_mult)
        cp = math.cos(self.pitch)
        vx = math.cos(self.yaw) * cp * spd
        vy = math.sin(self.pitch) * spd
        vz = math.sin(self.yaw) * cp * spd
        return vx, vy, vz

    def decide_guidance(self, sensors: list) -> tuple:
        """Return aggressive 3D thrust vector (gx, gy, gz) each in [-1, +1]."""
        out = self.guidance_net.forward(sensors)
        return out[0], out[1], out[2]

    def clone(self) -> "PodBrain":
        copy = PodBrain.__new__(PodBrain)
        copy.yaw = self.yaw
        copy.pitch = self.pitch
        copy.speed_mult = self.speed_mult
        copy.guidance_net = self.guidance_net.clone()
        return copy

    def mutate(
        self,
        yaw_std: float = 0.12,
        pitch_std: float = 0.08,
        speed_std: float = 0.10,
        net_rate: float = 0.28,
        net_strength: float = 0.22,
    ) -> None:
        self.yaw = wrap_angle(self.yaw + random.gauss(0.0, yaw_std))
        self.pitch = max(-1.25, min(1.25, self.pitch + random.gauss(0.0, pitch_std)))
        self.speed_mult = max(0.45, min(1.85, self.speed_mult + random.gauss(0.0, speed_std)))
        self.guidance_net.mutate(rate=net_rate, strength=net_strength)
