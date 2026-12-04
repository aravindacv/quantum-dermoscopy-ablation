"""Exact, batched, differentiable state-vector simulator (PyTorch, complex64).

The state of B samples on n qubits is a tensor of shape (B, 2, ..., 2).
Qubit i lives on tensor axis i + 1.
"""
import math
import torch
import torch.nn as nn


def apply1(psi, U, w):
    """Apply a one-qubit gate U, shape (2, 2) or (B, 2, 2), to qubit w."""
    p = psi.movedim(w + 1, -1)
    sh = p.shape
    if U.dim() == 2:
        p = p @ U.T
    else:
        p = (p.reshape(sh[0], -1, 2) @ U.transpose(1, 2)).reshape(sh)
    return p.movedim(-1, w + 1)


def cnot(psi, c, t):
    """CNOT with control c and target t."""
    p = psi.movedim((c + 1, t + 1), (1, 2))
    p = torch.stack([p[:, 0], p[:, 1].flip(1)], 1)
    return p.movedim((1, 2), (c + 1, t + 1))


def cz(psi, a, b):
    """Controlled-Z between qubits a and b."""
    p = psi.movedim((a + 1, b + 1), (1, 2))
    s = torch.ones(2, 2, dtype=p.dtype, device=p.device)
    s[1, 1] = -1
    return (p * s.view(1, 2, 2, *([1] * (p.dim() - 3)))).movedim((1, 2), (a + 1, b + 1))


def rot(th):
    """RZ(c) RY(b) RX(a) for angles th[..., 0:3] = (a, b, c)."""
    a, b, c = [th[..., i].to(torch.complex64) for i in range(3)]
    ca, sa, cb, sb = torch.cos(a / 2), torch.sin(a / 2), torch.cos(b / 2), torch.sin(b / 2)
    RX = torch.stack([torch.stack([ca, -1j * sa], -1), torch.stack([-1j * sa, ca], -1)], -2)
    RY = torch.stack([torch.stack([cb, -sb], -1), torch.stack([sb, cb], -1)], -2)
    ez = torch.exp(-0.5j * c)
    RZ = torch.stack([torch.stack([ez, torch.zeros_like(ez)], -1),
                      torch.stack([torch.zeros_like(ez), ez.conj()], -1)], -2)
    return RZ @ RY @ RX


HAD = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex64) / math.sqrt(2)


class QCircuit(nn.Module):
    """Variational circuit used as the core of the hybrid model.

    Encoding RY(pi q_i) on qubit i; n_l layers of RZ RY RX on every qubit, each followed
    (if ent=True) by a CNOT ring, cross CNOTs (i, i+2) for even i and long-range CZ
    (i, i + n_q // 2); Hadamard on every qubit; output = Pauli-Z expectation per qubit.
    Trainable parameters: 3 n_l n_q.
    """

    def __init__(self, nq, nl, ent=True):
        super().__init__()
        self.nq, self.nl, self.ent = nq, nl, ent
        self.qw = nn.Parameter(torch.randn(nl, nq, 3) * 0.1)

    def state(self, q):
        B, nq = q.shape[0], self.nq
        psi = torch.zeros(B, 2 ** nq, dtype=torch.complex64, device=q.device)
        psi[:, 0] = 1
        psi = psi.view(B, *([2] * nq))
        ang = math.pi * q
        for i in range(nq):
            c = torch.cos(ang[:, i] / 2).to(torch.complex64)
            s = torch.sin(ang[:, i] / 2).to(torch.complex64)
            psi = apply1(psi, torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2), i)
        for l in range(self.nl):
            U = rot(self.qw[l])
            for i in range(nq):
                psi = apply1(psi, U[i], i)
            if self.ent:
                for i in range(nq):
                    psi = cnot(psi, i, (i + 1) % nq)
                for i in range(0, nq, 2):
                    psi = cnot(psi, i, (i + 2) % nq)
                for i in range(nq // 2):
                    psi = cz(psi, i, i + nq // 2)
        H = HAD.to(q.device)
        for i in range(nq):
            psi = apply1(psi, H, i)
        return psi

    def forward(self, q):
        B = q.shape[0]
        pr = self.state(q).abs() ** 2
        return torch.stack([pr.select(i + 1, 0).reshape(B, -1).sum(1) - pr.select(i + 1, 1).reshape(B, -1).sum(1)
                            for i in range(self.nq)], 1)
