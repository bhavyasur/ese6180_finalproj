"""
ESE 6180 Final Project -- Koopman Controllers (Shannon's part: Goal 2 / Goal 3)

Prototype pipeline for a SafEDMD-style experiment.

  Step 1  Control-affine system with equilibrium at the origin (two test systems)
  Step 2  Data: d i.i.d. states in X for each constant input u in {0, ubar} (zero-order hold)
  Step 3  Bilinear EDMD surrogate in reduced lifted coordinates z = Phi_hat(x), Phi_hat(0) = 0:
              z+ ~= A z + B0 u + u * Bt z            (SafEDMD form, Strasser et al.)
  Step 4  Empirical proportional error constants:  ||r(x,u)|| <= c_x ||z|| + c_u |u|
  Step 5  Controller on the surrogate: lifted LQR u = K z   (stand-in for SafEDMD's SDP/SOS design)
  Step 6  Proposition 1 certificate on the ball ||z||_P <= r:
              rho_tilde(r) = rho + sqrt(cond P) * (c_x + c_u ||K|| + ||Bt|| ||K|| r / sqrt(lmin P)) < 1
  Step 7  Closed loop on the TRUE system + empirical region of attraction

Systems
  "benchmark" : SafEDMD's own example  x1' = -2 x1,  x2' = x2 - x1^2 + u   (Strasser et al., Eq. 35)
  "pendulum"  : inverted pendulum from pendulum/model.py, which calls the repo's dy2dt
                theta'' = (g/L) sin(theta) - b theta' + u/(m L^2),  theta measured from upright

Usage (from the repo root, e.g. in safedmd_experiment.ipynb):
    from safedmd.safedmd_pipeline import System, fit_bilinear, error_constants, ...

Requires: numpy, scipy.  (Plots live in the notebook.)
"""
import numpy as np

from pendulum.model import f_upright, g as G_PEND, L as L_PEND, M as M_PEND, B as B_PEND
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

rng = np.random.default_rng(0)


def set_seed(seed):
    """Reset the random generator so notebook runs are reproducible."""
    global rng
    rng = np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Step 1: systems
# ---------------------------------------------------------------------------
class System:
    def __init__(self, name, setting="prototype"):
        """name: "pendulum" or "benchmark".
        setting: "prototype" = original choices (pendulum dt=0.05 with quadratic observables);
                 "paper"     = choices from SafEDMD (Automatica 2026), Sec. 5 / App. D:
                               dt = 0.01, pendulum dictionary [theta, omega, sin(theta)],
                               benchmark dictionary [x1, x2, x2 - lam/(lam-2rho) x1^2].
        """
        self.name, self.setting = name, setting
        if name == "pendulum":
            self.g, self.L, self.m, self.b = G_PEND, L_PEND, M_PEND, B_PEND
            self.labels = (r"$\theta$", r"$\omega$")
            if setting == "paper":
                self.dt = 0.01
                self.X = np.array([[-1.0, 1.0], [-2.0, 2.0]])
                self.ubar, self.umax = 1.0, 10.0
            else:
                self.dt = 0.05
                self.X = np.array([[-0.8, 0.8], [-2.0, 2.0]])
                self.ubar, self.umax = 1.0, 6.0
        elif name == "benchmark":
            self.rho_, self.lam = -2.0, 1.0
            self.dt = 0.01
            self.X = np.array([[-1.0, 1.0], [-1.0, 1.0]])
            self.labels = (r"$x_1$", r"$x_2$")
            if setting == "paper":
                self.ubar, self.umax = 1.0, 1.0
            else:
                self.ubar, self.umax = 1.0, 10.0

    def f(self, x, u):
        if self.name == "pendulum":
            return f_upright(x, u, L=self.L, m=self.m, b=self.b)
        a, c = x[..., 0], x[..., 1]
        return np.stack([self.rho_ * a, self.lam * (c - a**2) + u], axis=-1)

    def step(self, x, u, n_sub=10):
        """Flow map over dt with u held constant (zero-order hold), RK4 substeps."""
        h = self.dt / n_sub
        for _ in range(n_sub):
            k1 = self.f(x, u); k2 = self.f(x + 0.5 * h * k1, u)
            k3 = self.f(x + 0.5 * h * k2, u); k4 = self.f(x + h * k3, u)
            x = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    def lift(self, x):
        """Reduced dictionary Phi_hat(x): contains the state, every entry vanishes at 0."""
        a, c = x[..., 0], x[..., 1]
        if self.name == "pendulum":
            if self.setting == "paper":
                feats = [a, c, np.sin(a)]
            else:
                feats = [a, c, np.sin(a) - a, np.cos(a) - 1.0, c * np.sin(a), c**2]
        else:
            q = c - self.lam / (self.lam - 2 * self.rho_) * a**2
            feats = [a, c, q] if self.setting == "paper" else [a, c, q, a * c]
        return np.stack(feats, axis=-1)

    def sample_X(self, d):
        lo, hi = self.X[:, 0], self.X[:, 1]
        return lo + (hi - lo) * rng.random((d, 2))


# ---------------------------------------------------------------------------
# Step 2 + 3: SafEDMD-style data and bilinear EDMD
#   u = 0 data:     z+ = A z                (no intercept: origin is an equilibrium)
#   u = ubar data:  z+ = A1 z + c           (intercept c = B0 ubar)
#   => B0 = c / ubar,  Bt = (A1 - A) / ubar
# ---------------------------------------------------------------------------
def fit_bilinear(sys, d, noise=0.0):
    """noise > 0: measured successors y~ = y + xi with xi uniform on [-noise, noise]^n (paper Sec. 5.2)."""
    X0, X1 = sys.sample_X(d), sys.sample_X(d)
    Y0, Y1 = sys.step(X0, 0.0), sys.step(X1, sys.ubar)
    if noise > 0:
        Y0 = Y0 + rng.uniform(-noise, noise, Y0.shape)
        Y1 = Y1 + rng.uniform(-noise, noise, Y1.shape)
    Z0, Z0p = sys.lift(X0), sys.lift(Y0)
    Z1, Z1p = sys.lift(X1), sys.lift(Y1)
    A = np.linalg.lstsq(Z0, Z0p, rcond=None)[0].T
    Z1a = np.hstack([Z1, np.ones((d, 1))])
    M = np.linalg.lstsq(Z1a, Z1p, rcond=None)[0].T
    A1, c = M[:, :-1], M[:, -1]
    return A, c / sys.ubar, (A1 - A) / sys.ubar


def predict(model, Z, u):
    A, B0, Bt = model
    return Z @ A.T + u[:, None] * B0[None, :] + u[:, None] * (Z @ Bt.T)


# ---------------------------------------------------------------------------
# Step 4: empirical proportional error constants (estimate on fresh data, not a certificate)
# ---------------------------------------------------------------------------
def error_constants(sys, model, n_test=5000):
    Xt = sys.sample_X(n_test)
    Z = sys.lift(Xt); nz = np.linalg.norm(Z, axis=1)
    e0 = sys.lift(sys.step(Xt, 0.0)) - predict(model, Z, np.zeros(n_test))
    c_x = np.max(np.linalg.norm(e0, axis=1) / nz)
    Ut = rng.uniform(-sys.umax, sys.umax, n_test)
    eu = sys.lift(sys.step(Xt, Ut)) - predict(model, Z, Ut)
    c_u = np.max(np.maximum(np.linalg.norm(eu, axis=1) - c_x * nz, 0) / np.abs(Ut))
    return c_x, c_u


# ---------------------------------------------------------------------------
# Step 5: controller (stand-in for SafEDMD's SDP): LQR on the linear part (A, B0)
# ---------------------------------------------------------------------------
def lifted_lqr(model, q=10.0):
    A, B0, _ = model
    Bz = B0.reshape(-1, 1)
    Q = np.eye(A.shape[0]); Q[0, 0] = Q[1, 1] = q
    R = np.array([[1.0]])
    P = solve_discrete_are(A, Bz, Q, R)
    return -np.linalg.solve(R + Bz.T @ P @ Bz, Bz.T @ P @ A)


def controllability_report(model):
    """Modal (PBH) test: how strongly does the input reach each eigen-direction of A?"""
    A, B0, _ = model
    ev, V = np.linalg.eig(A); W = np.linalg.inv(V)
    out = []
    for i in np.argsort(-np.abs(ev)):
        out.append((ev[i], abs(W[i] @ B0)))
    return out


def jacobian_lqr(sys, q=10.0):
    """Baseline that uses the TRUE model: LQR on the exact sampled-data linearization at 0."""
    e = 1e-6
    Ad = np.zeros((2, 2))
    for i in range(2):
        d = np.zeros(2); d[i] = e
        Ad[:, i] = (sys.step(d, 0.0) - sys.step(-d, 0.0)) / (2 * e)
    Bd = ((sys.step(np.zeros(2), e) - sys.step(np.zeros(2), -e)) / (2 * e)).reshape(2, 1)
    Q = q * np.eye(2); R = np.array([[1.0]])
    P = solve_discrete_are(Ad, Bd, Q, R)
    return -np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)


# ---------------------------------------------------------------------------
# Step 6: Proposition 1 certificate
# ---------------------------------------------------------------------------
def certificate(model, K, c_x, c_u):
    A, B0, Bt = model
    Acl = A + B0.reshape(-1, 1) @ K
    if np.max(np.abs(np.linalg.eigvals(Acl))) >= 1:
        return dict(ok=False, reason="surrogate closed loop not stable")
    P = solve_discrete_lyapunov(Acl.T, np.eye(A.shape[0]))
    lmin, lmax = np.linalg.eigvalsh(P)[[0, -1]]
    Ph = np.linalg.cholesky(P).T
    rho = np.linalg.norm(Ph @ Acl @ np.linalg.inv(Ph), 2)
    kP = np.sqrt(lmax / lmin)
    nK, nB = np.linalg.norm(K, 2), np.linalg.norm(Bt, 2)
    base = rho + kP * (c_x + c_u * nK)
    # bilinear term u*Bt*z with u = K z is quadratic: on ||z||_P <= r it adds kP*nB*nK*r/sqrt(lmin)
    r_max = (1 - base) * np.sqrt(lmin) / (kP * nB * nK) if base < 1 else 0.0
    return dict(ok=base < 1, rho=rho, condP=kP**2, rho_tilde0=base, r_max=r_max, P=P)


# ---------------------------------------------------------------------------
# Step 7: closed loop on the TRUE system
# ---------------------------------------------------------------------------
def simulate(sys, policy, x0, T):
    xs, x = [x0], x0.copy()
    for _ in range(T):
        x = sys.step(x, float(np.clip(policy(x), -sys.umax, sys.umax)))
        xs.append(x)
        if np.linalg.norm(x) > 10:
            break
    return np.array(xs)


def roa_grid(sys, policy, T, n=25, scale=1.5):
    a = np.linspace(scale * sys.X[0, 0], scale * sys.X[0, 1], n)
    c = np.linspace(scale * sys.X[1, 0], scale * sys.X[1, 1], n)
    ok = np.zeros((n, n), bool)
    for i, ai in enumerate(a):
        for j, cj in enumerate(c):
            ok[j, i] = np.linalg.norm(simulate(sys, policy, np.array([ai, cj]), T)[-1]) < 1e-2
    return a, c, ok


# ===========================================================================
# Step 8: SafEDMD controller design (Strasser et al., Automatica 2026, Theorem 4.1)
#
#   Decision variables: P = P^T > 0 (N x N), L (m x N), L_w (m x Nm), Lambda = Lambda^T > 0 (m x m),
#                       scalars nu > 0, tau > 0.          (here m = 1 input)
#   LMI (17) > 0 and LMI (18) <= 0, with the set  Delta_Phi = { psi : [psi;1]^T [[Q_z, s_z],[s_z^T, r_z]] [psi;1] >= 0 }
#   Controller (19):  mu(x) = (I - L_w (Lambda^{-1} kron Phi_hat(x)))^{-1} L P^{-1} Phi_hat(x)
#   Guarantee: exponential stability on  X_RoA = { x : Phi_hat(x)^T P^{-1} Phi_hat(x) <= 1 }  w.p. 1 - delta.
#
# Implementation: every LMI is affine in the stacked decision vector x_dec, so we write it once as
#   F(x_dec) = F0 + sum_i x_dec[i] * F_i   (numpy), then hand {F0, F_i} to an SDP solver.
# ===========================================================================
from dataclasses import dataclass


@dataclass
class DeltaPhi:
    """Quadratic set Delta_Phi of Eq. (16), stored through the 'tilde' (inverse) matrices used in (17)-(18)."""
    Qz: np.ndarray
    sz: np.ndarray
    rz: float

    @property
    def tilde(self):
        N = self.Qz.shape[0]
        M = np.block([[self.Qz, self.sz.reshape(N, 1)], [self.sz.reshape(1, N), np.array([[self.rz]])]])
        Mi = np.linalg.inv(M)
        return Mi[:N, :N], Mi[:N, N], Mi[N, N]          # Q_tilde, s_tilde, r_tilde

    @staticmethod
    def ball(N, rz):
        """Q_z = -I, s_z = 0:  Delta_Phi = { ||psi||^2 <= r_z }  (benchmark choice in the paper)."""
        return DeltaPhi(-np.eye(N), np.zeros(N), float(rz))


def _unpack(xd, N):
    """Stacked decision vector -> (P, L, Lw, lam, tau, nu) for m = 1."""
    iu = np.triu_indices(N)
    k = len(iu[0])
    P = np.zeros((N, N)); P[iu] = xd[:k]; P = P + P.T - np.diag(np.diag(P))
    L = xd[k:k + N].reshape(1, N)
    Lw = xd[k + N:k + 2 * N].reshape(1, N)
    lam, tau, nu = xd[k + 2 * N:k + 2 * N + 3]
    return P, L, Lw, lam, tau, nu


def n_decision(N):
    return N * (N + 1) // 2 + 2 * N + 3


def lmi17(model, c_x, c_u, dphi, xd):
    """Left-hand side of LMI (17) for m = 1 (Lambda is the scalar lam). Must be > 0."""
    A, B0, Bt = model
    N = A.shape[0]
    B0 = B0.reshape(N, 1)
    P, L, Lw, lam, tau, nu = _unpack(xd, N)
    Qt, st, rt = dphi.tilde
    st = st.reshape(N, 1)
    Z = np.zeros
    # block sizes: [N, m, N+m, N, N*m] = [N, 1, N+1, N, N]
    b11 = P - tau * np.eye(N)
    b12 = -Bt @ (lam * st) - B0 @ (Lw @ st)
    b13 = Z((N, N + 1))
    b14 = A @ P + B0 @ L
    b15 = Bt * lam + B0 @ Lw
    b22 = np.array([[lam * rt]]) - Lw @ st - st.T @ Lw.T
    b23 = -st.T @ np.hstack([Z((N, N)), Lw.T])          # -(I_m kron s~^T) [0; L_w]^T
    b24 = L
    b25 = Lw
    b33 = 0.5 * tau * np.diag(np.r_[np.full(N, c_x**-2), [c_u**-2]])
    b34 = np.vstack([P, L])
    b35 = -np.vstack([Z((N, N)), Lw])
    b44 = P
    b45 = Z((N, N))
    b55 = -lam * np.linalg.inv(Qt)
    upper = [[b11, b12, b13, b14, b15],
             [None, b22, b23, b24, b25],
             [None, None, b33, b34, b35],
             [None, None, None, b44, b45],
             [None, None, None, None, b55]]
    for i in range(5):                                   # fill the lower triangle ("star" blocks)
        for j in range(i):
            upper[i][j] = upper[j][i].T
    F = np.block(upper)
    return 0.5 * (F + F.T)


def lmi18(dphi, xd, N):
    """Left-hand side of LMI (18). Must be <= 0."""
    P, L, Lw, lam, tau, nu = _unpack(xd, N)
    Qt, st, rt = dphi.tilde
    st = st.reshape(N, 1)
    F = np.block([[np.array([[nu * rt - 1.0]]), -nu * st.T], [-nu * st, nu * Qt + P]])
    return 0.5 * (F + F.T)


def _affine(fun, n):
    """Write a matrix function that is affine in x as F0 + sum_i x_i F_i."""
    F0 = fun(np.zeros(n))
    Fi = [fun(np.eye(n)[i]) - F0 for i in range(n)]
    return F0, Fi


def safedmd_lmis(model, c_x, c_u, dphi, use18=True, eps=1e-7):
    """All constraints of Theorem 4.1 as a list of affine LMIs  F0 + sum x_i F_i  >= eps*I."""
    N = model[0].shape[0]
    n = n_decision(N)
    lmis = [_affine(lambda xd: lmi17(model, c_x, c_u, dphi, xd), n)]
    if use18:
        lmis.append(_affine(lambda xd: -lmi18(dphi, xd, N), n))        # -(18) >= 0
    k = n - 1                                                         # nu > 0 (explicit)
    lmis.append(_affine(lambda xd: np.array([[xd[k]]]), n))
    # objective: maximize trace(P)  (bigger P -> bigger region of attraction)
    c = np.zeros(n)
    iu = np.triu_indices(N)
    c[:len(iu[0])] = (iu[0] == iu[1]).astype(float)
    return lmis, c, n


# ---------------------------------------------------------------------------
# SDP solvers for:  maximize  c^T x  s.t.  F_k(x) >= 0   (feasibility margin first)
# ---------------------------------------------------------------------------
def _solve_cvxpy(lmis, c, n, eps, phase2=True):
    import cvxpy as cp
    x, t = cp.Variable(n), cp.Variable()

    def expr(F0, Fi):
        E = F0 + sum(x[i] * Fi[i] for i in range(n))
        return 0.5 * (E + E.T)

    exprs = [expr(F0, Fi) for F0, Fi in lmis]
    # phase 1: largest margin t (t > 0  <=>  strictly feasible)
    cons = [E - t * np.eye(E.shape[0]) >> 0 for E in exprs] + [t <= 1]
    cp.Problem(cp.Maximize(t), cons).solve()
    if t.value is None or t.value <= eps:
        return None, (t.value if t.value is not None else -np.inf)
    margin = t.value
    if not phase2:
        return x.value, margin
    # phase 2: maximize trace(P) while keeping a small strict margin
    cons = [E - eps * np.eye(E.shape[0]) >> 0 for E in exprs]
    cp.Problem(cp.Maximize(c @ x), cons).solve()
    return (x.value if x.value is not None else None), margin


def _solve_barrier(lmis, c, n, eps, phase2=True, iters=60):
    """Small log-det barrier (Newton) SDP solver, numpy only. Fallback when cvxpy is unavailable."""
    def newton(obj, xt, lmis_t, mu_seq):
        for mu in mu_seq:
            for _ in range(iters):
                Gs = [F0 + np.tensordot(xt, np.array(Fi), 1) for F0, Fi in lmis_t]
                Ginv = [np.linalg.inv(G) for G in Gs]
                g = -obj / mu
                H = np.zeros((len(xt), len(xt)))
                for Gi, (F0, Fi) in zip(Ginv, lmis_t):
                    W = [Gi @ F for F in Fi]
                    g -= np.array([np.trace(w) for w in W])
                    H += np.array([[np.sum(Wi * Wj.T) for Wj in W] for Wi in W])
                dx = -np.linalg.solve(H + 1e-12 * np.eye(len(xt)), g)
                if -g @ dx < 1e-9:
                    break
                s = 1.0
                while any(np.min(np.linalg.eigvalsh(F0 + np.tensordot(xt + s * dx, np.array(Fi), 1))) <= 0
                          for F0, Fi in lmis_t):
                    s *= 0.5
                    if s < 1e-12:
                        break
                xt = xt + 0.9 * s * dx
        return xt

    # phase 1: variables (x, t), constraints F_k(x) - t I >= 0, t <= 1; start at x = 0, t = -1
    lm1 = []
    for F0, Fi in lmis:
        I = np.eye(F0.shape[0])
        lm1.append((F0, [*Fi, -I]))
    lm1.append((np.array([[1.0]]), [np.zeros((1, 1))] * n + [-np.eye(1)]))        # 1 - t >= 0
    obj1 = np.r_[np.zeros(n), 1.0]
    xt = newton(obj1, np.r_[np.zeros(n), -1.0], lm1, [1.0, 1e-1, 1e-2, 1e-3, 1e-4])
    x1, margin = xt[:n], xt[n]
    if margin <= eps:
        return None, margin
    if not phase2:
        return x1, margin
    # phase 2: maximize trace(P) subject to F_k(x) - eps I >= 0, starting from phase-1 point
    lm2 = [(F0 - eps * np.eye(F0.shape[0]), Fi) for F0, Fi in lmis]
    x2 = newton(c, x1, lm2, [1.0, 1e-1, 1e-2, 1e-3, 1e-4])
    return x2, margin


def safedmd_design(model, c_x, c_u, dphi, use18=True, solver="auto", eps=1e-7):
    """Solve Theorem 4.1's SDP. Returns dict with P, L, Lw, lam, tau, nu, margin  (or None if infeasible)."""
    lmis, c, n = safedmd_lmis(model, c_x, c_u, dphi, use18, eps)
    if solver == "auto":
        try:
            import cvxpy  # noqa: F401
            solver = "cvxpy"
        except ImportError:
            solver = "barrier"
    # without (18) nothing bounds P, so only a feasibility point is computed (paper's pre-step)
    xd, margin = (_solve_cvxpy if solver == "cvxpy" else _solve_barrier)(lmis, c, n, eps, phase2=use18)
    if xd is None:
        return dict(feasible=False, margin=margin, solver=solver)
    N = model[0].shape[0]
    P, L, Lw, lam, tau, nu = _unpack(xd, N)
    # independent check of the LMIs at the returned point
    ev17 = np.min(np.linalg.eigvalsh(lmi17(model, c_x, c_u, dphi, xd)))
    ev18 = np.max(np.linalg.eigvalsh(lmi18(dphi, xd, N)))
    return dict(feasible=True, margin=margin, solver=solver, P=P, L=L, Lw=Lw, lam=lam, tau=tau, nu=nu,
                Pinv=np.linalg.inv(P), K=L @ np.linalg.inv(P), min_eig_17=ev17, max_eig_18=ev18)


def delta_phi_from_paper(model, c_x, c_u, rz=2.5, rt_pre=1.0, solver="auto"):
    """Two-step choice of Delta_Phi used for the pendulum in the paper (Sec. 5.2):
    1) solve (17) with Q~_z = -I, s~_z = 0 and an arbitrary r~_z = rt_pre > 0, without (18) -> P;
    2) Q_z = -P^{-1}/||P^{-1}||_2, s_z = 0, r_z = rz (paper: 2.5)."""
    N = model[0].shape[0]
    pre = safedmd_design(model, c_x, c_u, DeltaPhi(-np.eye(N), np.zeros(N), 1.0 / rt_pre), use18=False, solver=solver)
    if not pre["feasible"]:
        return None
    Pinv = pre["Pinv"]
    return DeltaPhi(-Pinv / np.linalg.norm(Pinv, 2), np.zeros(N), rz)


def safedmd_policy(sys, des):
    """Controller (19), m = 1:  u = (L P^{-1} z) / (1 - L_w z / lam),  z = Phi_hat(x)."""
    LPinv, Lw, lam = des["K"].ravel(), des["Lw"].ravel(), des["lam"]

    def mu(x):
        z = sys.lift(x)
        return float((LPinv @ z) / (1.0 - (Lw @ z) / lam))
    return mu


def certified_region(sys, des, n=201):
    """Level c* = min(1, min of V on the boundary of X): the certified set {V <= c*} lies inside X,
    where the error bound holds. Also returns V on a grid and the max |u| on the certified set."""
    Pinv = des["Pinv"]
    V = lambda x: np.einsum("...i,ij,...j->...", sys.lift(x), Pinv, sys.lift(x))
    (a0, a1), (b0, b1) = sys.X
    s = np.linspace(0, 1, 400)
    edge = np.concatenate([np.c_[a0 + (a1 - a0) * s, np.full_like(s, b0)],
                           np.c_[a0 + (a1 - a0) * s, np.full_like(s, b1)],
                           np.c_[np.full_like(s, a0), b0 + (b1 - b0) * s],
                           np.c_[np.full_like(s, a1), b0 + (b1 - b0) * s]])
    c_star = min(1.0, 0.999 * V(edge).min())
    ga, gb = np.linspace(a0, a1, n), np.linspace(b0, b1, n)
    G = np.stack(np.meshgrid(ga, gb), -1)
    VG = V(G)
    mu = safedmd_policy(sys, des)
    inside = G[VG <= c_star]
    u_max = max((abs(mu(x)) for x in inside[:: max(1, len(inside) // 2000)]), default=0.0)
    return dict(c_star=c_star, grid=(ga, gb, VG), V=V, u_max_on_set=u_max, area_frac=(VG <= c_star).mean())
