"""Parameter sets for Family A (single gauge). The answer key is `value`."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

SWEEP_START_DEG = -135.0  # theta of fraction 0 (clockwise from 12 o'clock)
SWEEP_DEG = 270.0


@dataclass(frozen=True)
class GaugeParams:
    value: float
    scale_type: str  # "linear" | "log" | "dual"
    vmin: float
    vmax: float
    units: str
    seed: int
    major_div: int = 10
    minor_div: int = 5
    size: int = 512
    sec_units: str = ""
    sec_a: float = 0.0  # secondary value = sec_a * value + sec_b
    sec_b: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "GaugeParams":
        return GaugeParams(**d)

    @property
    def decades(self) -> int:
        return int(round(math.log10(self.vmax / self.vmin)))

    def fraction(self, value: float | None = None) -> float:
        v = self.value if value is None else value
        if self.scale_type == "log":
            return math.log10(v / self.vmin) / math.log10(self.vmax / self.vmin)
        return (v - self.vmin) / (self.vmax - self.vmin)

    def theta(self, value: float | None = None) -> float:
        return SWEEP_START_DEG + SWEEP_DEG * self.fraction(value)

    def scale_spec(self) -> dict:
        """What an operator reads off the printed dial: no value, no style."""
        return {"scale_type": self.scale_type, "vmin": self.vmin, "vmax": self.vmax}


# units, vmin, vmax, major_div, minor_div. Total minor divisions <= 60.
LINEAR_PRESETS = [
    ("bar", 0, 10, 10, 5), ("bar", 0, 16, 8, 4), ("psi", 0, 160, 8, 4),
    ("psi", 0, 100, 10, 5), ("degC", 0, 120, 12, 5), ("degC", -20, 60, 8, 5),
    ("V", 0, 300, 6, 5), ("A", 0, 50, 10, 5), ("m3/h", 0, 100, 10, 5),
    ("kPa", 0, 600, 12, 5), ("MPa", 0, 2.5, 10, 5), ("%RH", 0, 100, 10, 5),
]
# units, vmin, decades
LOG_PRESETS = [
    ("ppm", 1, 3), ("uS/cm", 10, 3), ("lux", 1, 3), ("Pa", 0.1, 3),
    ("kohm", 1, 3), ("ppm", 1, 2), ("mbar", 0.01, 3),
]
# units, vmin, vmax, major, minor, sec_units, a, b
DUAL_PRESETS = [
    ("psi", 0, 100, 10, 5, "bar", 0.0689476, 0.0),
    ("kPa", 0, 600, 12, 5, "psi", 0.145038, 0.0),
    ("degC", 0, 100, 10, 5, "degF", 1.8, 32.0),
    ("bar", 0, 10, 10, 5, "psi", 14.5038, 0.0),
]

SCALE_TYPES = ("linear", "log", "dual")


def derive_seed(dataset_seed: int, index: int) -> int:
    return int(np.random.SeedSequence([dataset_seed, index]).generate_state(1)[0])


def sample_gauge_params(dataset_seed: int, index: int, scale_type: str | None = None) -> GaugeParams:
    seed = derive_seed(dataset_seed, index)
    rng = np.random.default_rng(seed)
    st = scale_type or SCALE_TYPES[index % 3]
    if st == "log":
        units, vmin, dec = LOG_PRESETS[int(rng.integers(len(LOG_PRESETS)))]
        vmax = vmin * 10 ** dec
        m = int(rng.integers(1, 10))
        k = int(rng.integers(0, dec))
        value = round(m * vmin * 10 ** k, 9)
        return GaugeParams(value, "log", float(vmin), float(vmax), units, seed, major_div=dec, minor_div=9)
    if st == "dual":
        units, vmin, vmax, mj, mn, su, a, b = DUAL_PRESETS[int(rng.integers(len(DUAL_PRESETS)))]
    else:
        units, vmin, vmax, mj, mn = LINEAR_PRESETS[int(rng.integers(len(LINEAR_PRESETS)))]
        su, a, b = "", 0.0, 0.0
    total = mj * mn
    kk = int(rng.integers(0, total + 1))
    value = round(vmin + kk * (vmax - vmin) / total, 9)
    return GaugeParams(value, st, float(vmin), float(vmax), units, seed, mj, mn,
                       sec_units=su, sec_a=a, sec_b=b)
