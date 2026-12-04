"""Hybrid head used in the sweep: features -> pre-network -> core -> linear read-out."""
import torch.nn as nn
from .simulator import QCircuit


def twin_hidden(nq, nl):
    """Hidden width of the classical twin so that 2 nq h + h + nq is closest to 3 nl nq."""
    return max(1, round((3 * nl * nq - nq) / (2 * nq + 1)))


class Head(nn.Module):
    """kind: 'linear' (1536 -> 11), 'quantum' (entangled circuit), 'noent' (same circuit,
    no entangling gates) or 'classical' (parameter-matched two-layer tanh perceptron).

    Non-linear heads: Linear(din, 64) -> GELU -> Dropout(0.1) -> Linear(64, nq) -> tanh
    -> core -> Linear(nq, 11).
    """

    def __init__(self, kind, nq=10, nl=5, monet=False):
        super().__init__()
        self.kind = kind
        din = 1536 + (7 if monet else 0)
        if kind == "linear":
            self.out = nn.Linear(din, 11)
            return
        self.pre = nn.Sequential(nn.Linear(din, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, nq), nn.Tanh())
        if kind == "classical":
            h = twin_hidden(nq, nl)
            self.core = nn.Sequential(nn.Linear(nq, h), nn.Tanh(), nn.Linear(h, nq), nn.Tanh())
        elif kind in ("quantum", "noent"):
            self.core = QCircuit(nq, nl, ent=(kind == "quantum"))
        else:
            raise ValueError(kind)
        self.out = nn.Linear(nq, 11)

    def forward(self, f):
        if self.kind == "linear":
            return self.out(f)
        return self.out(self.core(self.pre(f)))
