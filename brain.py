"""
brain.py - Pure-Python Neural Network for the Full Solar System Orbital AI.

Two-phase brain:
  1. Launch Network (5 -> 10 -> 2):
     Reads normalized vector to any target anywhere in the 12,000 x 7,500
     Solar System and outputs full-circle launch angle offset & speed factor.
  2. Guidance Network (8 -> 12 -> 3):
     Engages when entering a planet's atmosphere or approaching any orbital
     target, actively firing 2D course-correction thrusters + descent flare.
"""

import math
import random


def _tanh(x: float) -> float:
    if x > 12.0:
        return 1.0
    if x < -12.0:
        return -1.0
    return math.tanh(x)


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
        self.b1 = [random.gauss(0.0, 0.25) for _ in range(n_hidden)]

        self.w2 = [
            [random.gauss(0.0, s2) for _ in range(n_hidden)]
            for _ in range(n_out)
        ]
        self.b2 = [random.gauss(0.0, 0.25) for _ in range(n_out)]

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

    def mutate(self, rate: float = 0.16, strength: float = 0.05) -> None:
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

    @staticmethod
    def crossover(a: "TinyMLP", b: "TinyMLP") -> "TinyMLP":
        child = a.clone()
        for j in range(child.n_hidden):
            if random.random() < 0.5:
                child.b1[j] = b.b1[j]
            for i in range(child.n_in):
                if random.random() < 0.5:
                    child.w1[j][i] = b.w1[j][i]
        for k in range(child.n_out):
            if random.random() < 0.5:
                child.b2[k] = b.b2[k]
            for j in range(child.n_hidden):
                if random.random() < 0.5:
                    child.w2[k][j] = b.w2[k][j]
        return child


class PodBrain:
    """Two-phase spacecraft brain supporting full 360-degree interplanetary travel."""

    def __init__(self):
        # Phase 1: Interplanetary launch (angle + speed)
        self.launch_net = TinyMLP(5, 10, 2)
        # Phase 2: In-atmosphere / terminal 2D course correction + glide flare
        self.guidance_net = TinyMLP(8, 12, 3)

    def decide_launch(self, mission_inputs: list, base_speed: float) -> tuple:
        """Return (launch_angle_rad [-pi..pi], launch_speed) in full 360 degrees."""
        out = self.launch_net.forward(mission_inputs)
        # Full 360-degree launch freedom so any planet, moon, or deep-space target is reachable!
        angle_rad = out[0] * math.pi
        speed = base_speed * (0.95 + out[1] * 0.55)
        return angle_rad, max(350.0, speed)

    def decide_guidance(self, sensor_inputs: list) -> tuple:
        """Return (thrust_x [-1..1], thrust_y [-1..1], glide_brake [0..1])."""
        out = self.guidance_net.forward(sensor_inputs)
        return out[0], out[1], 0.5 * (out[2] + 1.0)

    def clone(self) -> "PodBrain":
        copy = PodBrain.__new__(PodBrain)
        copy.launch_net = self.launch_net.clone()
        copy.guidance_net = self.guidance_net.clone()
        return copy

    def mutate(self, rate: float = 0.16, strength: float = 0.05) -> None:
        self.launch_net.mutate(rate=rate, strength=strength)
        self.guidance_net.mutate(rate=rate, strength=strength)

    @staticmethod
    def crossover(a: "PodBrain", b: "PodBrain") -> "PodBrain":
        child = PodBrain.__new__(PodBrain)
        child.launch_net = TinyMLP.crossover(a.launch_net, b.launch_net)
        child.guidance_net = TinyMLP.crossover(a.guidance_net, b.guidance_net)
        return child
