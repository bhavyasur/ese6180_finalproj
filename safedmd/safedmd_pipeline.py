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
  "pendulum"  : inverted pendulum, extended from thecodebeatz/pendulum-simulation (dy2dt)
                theta'' = (g/L) sin(theta) - b theta' + u/(m L^2),  theta measured from upright

Requires: numpy, scipy, matplotlib.
"""
import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# Step 1: systems
# ---------------------------------------------------------------------------
class System:
    def __init__(self, name):
        self.name = name
        if name == "pendulum":
            self.g, self.L, self.m, self.b = 9.8, 1.0, 1.0, 0.1
            self.dt = 0.05
            self.X = np.array([[-0.8, 0.8], [-2.0, 2.0]])
            self.ubar, self.umax = 1.0, 6.0
            self.labels = (r"$\theta$", r"$\omega$")
        elif name == "benchmark":
            self.rho_, self.lam = -2.0, 1.0
            self.dt = 0.01
            self.X = np.array([[-1.0, 1.0], [-1.0, 1.0]])
            self.ubar, self.umax = 1.0, 10.0
            self.labels = (r"$x_1$", r"$x_2$")

    def f(self, x, u):
        a, c = x[..., 0], x[..., 1]
        if self.name == "pendulum":
            return np.stack([c, (self.g / self.L) * np.sin(a) - self.b * c
                             + u / (self.m * self.L**2)], axis=-1)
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
            feats = [a, c, np.sin(a) - a, np.cos(a) - 1.0, c * np.sin(a), c**2]
        else:  # dictionary (36) of Strasser et al.
            feats = [a, c, c - self.lam / (self.lam - 2 * self.rho_) * a**2, a * c]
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
def fit_bilinear(sys, d):
    X0, X1 = sys.sample_X(d), sys.sample_X(d)
    Z0, Z0p = sys.lift(X0), sys.lift(sys.step(X0, 0.0))
    Z1, Z1p = sys.lift(X1), sys.lift(sys.step(X1, sys.ubar))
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


def run(name, T_sim, d_list):
    sys = System(name)
    print(f"\n=== {name}  (dt = {sys.dt}, dictionary size N = {sys.lift(np.zeros(2)).size}) ===")
    model = fit_bilinear(sys, max(d_list))
    print("Eigenvalues of lifted A and modal input gain |w_i^T B0|:")
    for ev, gain in controllability_report(model):
        tag = "  <-- unstable" if abs(ev) > 1 else ""
        print(f"   lambda = {ev.real:+.4f}{ev.imag:+.4f}j   |w^T B0| = {gain:.2e}{tag}")
    print(f"{'d':>7} {'c_x':>9} {'c_u':>9} {'rho':>7} {'cond(P)':>10} {'rho~(0)':>9} {'r_max':>8}")
    for d in d_list:
        m = fit_bilinear(sys, d)
        c_x, c_u = error_constants(sys, m)
        K = lifted_lqr(m)
        cert = certificate(m, K, c_x, c_u)
        if "rho" in cert:
            print(f"{d:>7} {c_x:9.4f} {c_u:9.4f} {cert['rho']:7.4f} {cert['condP']:10.1f} "
                  f"{cert['rho_tilde0']:9.4f} {cert['r_max']:8.4f}")
        else:
            print(f"{d:>7} {c_x:9.4f} {c_u:9.4f}   -- {cert['reason']}")
    K = lifted_lqr(model)
    policy = lambda x: (K @ sys.lift(x)).item()
    return sys, policy


if __name__ == "__main__":
    out = {}
    out["benchmark"] = run("benchmark", 600, [50, 200, 1000, 5000])
    out["pendulum"] = run("pendulum", 200, [100, 1000, 10000])

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, (name, T) in enumerate([("benchmark", 600), ("pendulum", 200)]):
        sys, pol = out[name]
        a, c, ok = roa_grid(sys, pol, T)
        ax[k].contourf(a, c, ok.astype(float), levels=[-0.5, 0.5, 1.5], colors=["#eeeeee", "#7fb3d5"])
        ax[k].add_patch(plt.Rectangle((sys.X[0, 0], sys.X[1, 0]), np.ptp(sys.X[0]), np.ptp(sys.X[1]),
                                      fill=False, ls="--", color="k", label="data set X"))
        ax[k].set_title(f"{name}: empirical ROA of lifted LQR ({ok.mean():.0%} of grid)")
        ax[k].set_xlabel(sys.labels[0]); ax[k].set_ylabel(sys.labels[1]); ax[k].legend(loc="upper right")
    plt.tight_layout(); plt.savefig("prototype_roa.png", dpi=130)
    print("\nSaved prototype_roa.png")
