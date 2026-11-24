import numpy as np
from scipy import stats

def rubin(estymatory, wariancje, v_com, alfa=0.05):
    est = np.array(estymatory, dtype=float)
    war = np.array(wariancje, dtype=float)
    m = len(est)

    theta = np.mean(est)
    s2_w = np.mean(war)
    s2_m = np.var(est, ddof=1)
    s2_tot = s2_w + ((m + 1) / m) * s2_m
    se = np.sqrt(s2_tot)

    gamma = ((m + 1) / m) * (s2_m / s2_w)
    v_44 = (m - 1) * (1 + s2_w / ((1 + 1/m) * s2_m))**2
    tau = (1 + 1/m) * s2_m / s2_tot
    v_obs = (1 - tau) * v_com * (v_com + 1) / (v_com + 3)
    v_49 = 1 / (1/v_44 + 1/v_obs)

    t_stat = theta / se
    p = 2 * stats.t.sf(abs(t_stat), v_49)
    t_kryt = stats.t.ppf(1 - alfa/2, v_49)

    ci_dol = theta - t_kryt * se
    ci_gora = theta + t_kryt * se

    return {
        "theta": theta,
        "s2_w": s2_w,
        "s2_m": s2_m,
        "s2_tot": s2_tot,
        "se": se,
        "gamma": gamma,
        "lambda_": tau,
        "v_44": v_44,
        "v_obs": v_obs,
        "v_49": v_49,
        "t": t_stat,
        "p": p,
        "ci_dol": ci_dol,
        "ci_gora": ci_gora
    }