import numpy as np


def _as_2d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        return arr[:, None]
    return arr


# ---------------------------------------------------------------------------
# 1. Certificate Breakdown & Sensitivity
# ---------------------------------------------------------------------------
def certificate_breakdown(
    rho: float,
    P: np.ndarray,
    K: np.ndarray,
    c_x: float,
    c_u: float,
    rho_tilde: float | None = None,
) -> dict:
    """Break down rho_tilde into nominal contraction and state/control error terms."""
    P = _as_2d(P)
    K = _as_2d(K)

    eigvals = np.linalg.eigvalsh(P)
    lam_min = float(np.min(eigvals))
    lam_max = float(np.max(eigvals))
    kappa_P = float(lam_max / max(lam_min, 1e-15))
    sqrt_kappa = float(np.sqrt(kappa_P))

    k_norm = float(np.linalg.norm(K, ord=2))
    term_state = sqrt_kappa * float(c_x)
    term_ctrl = sqrt_kappa * float(c_u) * k_norm
    reconstructed_rho_tilde = float(rho) + term_state + term_ctrl

    reported_rho_tilde = float(rho_tilde) if rho_tilde is not None else reconstructed_rho_tilde
    margin_to_1 = 1.0 - reported_rho_tilde

    # Max allowed state error c_x (with c_u=0) or control error c_u (with c_x=0)
    # to reach target_rho < 1, holding rho, P, K fixed.
    def max_error_for_target(target_rho: float = 0.99):
        avail = target_rho - float(rho)
        if avail <= 0 or sqrt_kappa <= 0:
            return 0.0, 0.0
        max_cx = avail / sqrt_kappa
        max_cu = avail / (sqrt_kappa * max(k_norm, 1e-15)) if k_norm > 1e-15 else np.inf
        return float(max_cx), float(max_cu)

    max_cx_099, max_cu_099 = max_error_for_target(0.99)

    return {
        "rho_nominal": float(rho),
        "kappa_P": kappa_P,
        "sqrt_kappa_P": sqrt_kappa,
        "K_spectral_norm": k_norm,
        "state_err_term": term_state,
        "ctrl_err_term": term_ctrl,
        "reconstructed_rho_tilde": reconstructed_rho_tilde,
        "reported_rho_tilde": reported_rho_tilde,
        "certified": bool(reported_rho_tilde < 1.0),
        "margin_to_1": float(margin_to_1),
        "max_cx_for_0.99": max_cx_099,
        "max_cu_for_0.99": max_cu_099,
    }


def certificate_sensitivity_sweep(
    cert_fn,
    sys_cfg,
    d_list: list[int],
) -> list[dict]:
    """Sweep dictionary dimension d and record how certificate terms behave."""
    rows = []
    for d in d_list:
        res = cert_fn(sys_cfg, d=d)
        # Expects res to contain rho, rho_tilde, P, K, c_x, c_u (adapt keys if needed)
        bd = certificate_breakdown(
            rho=res["rho"],
            P=res["P"],
            K=res["K"],
            c_x=res["c_x"],
            c_u=res["c_u"],
            rho_tilde=res.get("rho_tilde"),
        )
        bd["d"] = int(d)
        rows.append(bd)
    return rows


# ---------------------------------------------------------------------------
# 2. Empirical Decay & Closed-Loop Rollout Metrics
# ---------------------------------------------------------------------------
def empirical_decay_rate(
    tr: np.ndarray,
    dt: float,
    tail_frac: float = 0.7,
    floor: float = 1e-9,
) -> dict:
    """Fit exponential decay ||x_k|| ~ M_emp * rho_emp^k on the decaying tail."""
    tr = _as_2d(tr)
    norms = np.linalg.norm(tr, axis=1)

    valid = np.where(norms > floor)[0]
    if len(valid) < 5:
        return {
            "rho_emp_step": np.nan,
            "alpha_sec": np.nan,
            "M_emp": np.nan,
            "r2": np.nan,
            "fit_start_idx": np.nan,
            "fit_end_idx": np.nan,
        }

    end_idx = int(valid[-1] + 1)
    trimmed = norms[:end_idx]
    start_idx = int(len(trimmed) * (1.0 - tail_frac))
    start_idx = min(start_idx, len(trimmed) - 3)

    k = np.arange(start_idx, len(trimmed), dtype=float)
    y = np.log(trimmed[start_idx:])

    slope, intercept = np.polyfit(k, y, 1)
    y_pred = slope * k + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 1.0

    rho_step = float(np.exp(slope))
    alpha_sec = float(-slope / dt) if dt > 0 else np.nan
    m_emp = float(np.exp(intercept))

    return {
        "rho_emp_step": rho_step,
        "alpha_sec": alpha_sec,
        "M_emp": m_emp,
        "r2": r2,
        "fit_start_idx": int(start_idx),
        "fit_end_idx": int(end_idx),
    }


def trajectory_performance(
    tr: np.ndarray,
    pol,
    dt: float,
    tol: float = 1e-3,
    x_bound: float | np.ndarray | None = None,
) -> dict:
    """Compute convergence, settling time, box containment, and control effort."""
    tr = _as_2d(tr)
    norms = np.linalg.norm(tr, axis=1)
    u_hist = np.array([float(pol(x)) for x in tr[:-1]], dtype=float) if len(tr) > 1 else np.array([])

    converged = bool(norms[-1] < tol)
    settling_time = np.nan
    for idx in np.where(norms < tol)[0]:
        if np.all(norms[idx:] < tol):
            settling_time = float(idx * dt)
            break

    in_box_frac = (
        float(np.mean(np.all(np.abs(tr) <= x_bound, axis=1)))
        if x_bound is not None
        else np.nan
    )

    return {
        "converged": converged,
        "final_norm": float(norms[-1]),
        "peak_norm": float(np.max(norms)),
        "settling_time_s": settling_time,
        "in_box_frac": in_box_frac,
        "max_abs_u": float(np.max(np.abs(u_hist))) if len(u_hist) else 0.0,
        "u_energy": float(np.sum(u_hist ** 2) * dt) if len(u_hist) else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Quantitative ROA Summary
# ---------------------------------------------------------------------------
def summarize_roa_grid(
    X0_grid: np.ndarray,
    converged_mask: np.ndarray,
    x_bound: float | np.ndarray | None = None,
    u_peak_grid: np.ndarray | None = None,
    final_norm_grid: np.ndarray | None = None,
) -> dict:
    """Quantify empirical ROA coverage, box overlap, and boundary/effort stats."""
    pts = _as_2d(X0_grid)
    conv = np.asarray(converged_mask, dtype=bool).ravel()
    assert len(pts) == len(conv), "X0_grid and converged_mask must have the same length."

    total = len(conv)
    roa_frac = float(np.mean(conv))
    conv_pts = pts[conv]
    failed_pts = pts[~conv]

    summary = {
        "n_grid_points": int(total),
        "n_converged": int(np.sum(conv)),
        "roa_fraction": roa_frac,
        "max_norm_in_roa": float(np.max(np.linalg.norm(conv_pts, axis=1))) if len(conv_pts) else 0.0,
        "max_abs_coord_in_roa": np.max(np.abs(conv_pts), axis=0) if len(conv_pts) else np.zeros(pts.shape[1]),
        "min_norm_outside_roa": float(np.min(np.linalg.norm(failed_pts, axis=1))) if len(failed_pts) else np.nan,
    }

    if x_bound is not None:
        in_box = np.all(np.abs(pts) <= x_bound, axis=1)
        n_in_box = int(np.sum(in_box))
        n_out_box = int(np.sum(~in_box))
        summary.update({
            "in_box_roa_fraction": float(np.mean(conv[in_box])) if n_in_box > 0 else np.nan,
            "out_of_box_roa_fraction": float(np.mean(conv[~in_box])) if n_out_box > 0 else np.nan,
            "roa_inside_box_share": float(np.sum(conv & in_box) / max(np.sum(conv), 1)),
        })

    if u_peak_grid is not None:
        u_pk = np.asarray(u_peak_grid, dtype=float).ravel()
        summary["roa_max_abs_u"] = float(np.max(u_pk[conv])) if np.any(conv) else np.nan
        summary["roa_p95_abs_u"] = float(np.percentile(u_pk[conv], 95)) if np.any(conv) else np.nan

    if final_norm_grid is not None:
        fn = np.asarray(final_norm_grid, dtype=float).ravel()
        summary["median_final_norm_all"] = float(np.median(fn))
        summary["median_final_norm_roa"] = float(np.median(fn[conv])) if np.any(conv) else np.nan

    return summary