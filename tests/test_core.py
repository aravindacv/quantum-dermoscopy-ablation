import math
import numpy as np
import torch
from qda.simulator import QCircuit, apply1, cnot, cz
from qda.models import Head, twin_hidden
from qda.metrics import mauc
from qda.kernels import geometric_difference

torch.manual_seed(0)


def dense(n, gate):
    """Full 2^n x 2^n matrix of a simulator operation, built column by column."""
    cols = []
    for j in range(2 ** n):
        e = torch.zeros(1, 2 ** n, dtype=torch.complex64); e[0, j] = 1
        cols.append(gate(e.view(1, *([2] * n))).reshape(-1))
    return torch.stack(cols, 1)


def test_state_is_normalised():
    for ent in (True, False):
        psi = QCircuit(6, 3, ent).state(torch.rand(5, 6) * 2 - 1)
        assert torch.allclose((psi.abs() ** 2).reshape(5, -1).sum(1), torch.ones(5), atol=1e-5)


def test_cnot_and_cz_match_their_matrices():
    X = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64); I = torch.eye(2, dtype=torch.complex64)
    P0 = torch.tensor([[1, 0], [0, 0]], dtype=torch.complex64); P1 = torch.tensor([[0, 0], [0, 1]], dtype=torch.complex64)
    ref = torch.kron(P0, torch.kron(I, I)) + torch.kron(P1, torch.kron(I, X))          # control 0, target 2
    assert torch.allclose(dense(3, lambda p: cnot(p, 0, 2)), ref)
    Z = torch.diag(torch.tensor([1, -1], dtype=torch.complex64))
    refz = torch.kron(P0, torch.kron(I, I)) + torch.kron(P1, torch.kron(Z, I))       # qubits 0 and 1
    assert torch.allclose(dense(3, lambda p: cz(p, 0, 1)), refz)


def test_single_qubit_gate_matches_kron():
    U = torch.linalg.qr(torch.randn(2, 2, dtype=torch.complex64))[0].contiguous()
    I = torch.eye(2, dtype=torch.complex64)
    assert torch.allclose(dense(3, lambda p: apply1(p, U, 1)), torch.kron(I, torch.kron(U, I)), atol=1e-6)


def test_unentangled_circuit_is_a_sine_unit():
    """Proposition: each output of the unentangled circuit is a sin(pi q) + b cos(pi q), with a^2 + b^2 <= 1."""
    c = QCircuit(4, 5, ent=False)
    with torch.no_grad():
        c.qw.normal_(0, 1.0)
        q = torch.linspace(-1, 1, 101).unsqueeze(1).repeat(1, 4)
        y = c(q).numpy()
    A = np.stack([np.sin(math.pi * q[:, 0].numpy()), np.cos(math.pi * q[:, 0].numpy())], 1)
    for i in range(4):
        coef, *_ = np.linalg.lstsq(A, y[:, i], rcond=None)
        assert np.abs(A @ coef - y[:, i]).max() < 1e-5
        assert (coef ** 2).sum() <= 1 + 1e-5


def test_entangled_circuit_is_not_separable_in_general():
    c = QCircuit(4, 2, ent=True)
    with torch.no_grad():
        c.qw.normal_(0, 1.0)
        q = torch.linspace(-1, 1, 101).unsqueeze(1).repeat(1, 4); q[:, 1] = 0.3   # vary qubits 0, 2, 3 together
        y = c(q).numpy()
    A = np.stack([np.sin(math.pi * q[:, 0].numpy()), np.cos(math.pi * q[:, 0].numpy())], 1)
    res = [np.abs(A @ np.linalg.lstsq(A, y[:, i], rcond=None)[0] - y[:, i]).max() for i in range(4)]
    assert max(res) > 1e-3


def test_twin_matches_circuit_parameter_count():
    for nq in (4, 6, 8, 10):
        for nl in (2, 5):
            q = sum(p.numel() for p in Head("quantum", nq, nl).core.parameters())
            c = sum(p.numel() for p in Head("classical", nq, nl).core.parameters())
            assert q == 3 * nl * nq
            assert abs(c - q) <= 2 * nq + 1, (nq, nl, q, c)
            assert twin_hidden(nq, nl) >= 1


def test_heads_output_shape():
    f = torch.randn(3, 1536)
    for kind in ("linear", "quantum", "noent", "classical"):
        assert Head(kind, 4, 2)(f).shape == (3, 11)


def test_macro_auroc_perfect_and_random():
    Y = np.eye(3)[np.arange(30) % 3]
    assert mauc(Y, Y) == 1.0
    assert abs(mauc(Y, 1 - Y)) < 1e-12


def test_geometric_difference_of_identical_kernels_is_about_one():
    X = np.random.default_rng(0).normal(size=(50, 4)); K = np.exp(-((X[:, None] - X[None]) ** 2).sum(-1))
    assert abs(geometric_difference(K, K, 1e-6) - 1) < 1e-2
