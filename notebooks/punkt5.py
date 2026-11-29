from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
from scipy import stats
import statsmodels.formula.api as smf

base_dir = Path(r"C:\Users\julia\Downloads")
df = pd.read_csv(base_dir / "data" / "raw" / "ka13.csv")
df.columns = [c.lower() for c in df.columns]
df["M"] = df["y_t2"].isna().astype(int)

obs = df[df["M"] == 0].copy()
miss = df[df["M"] == 1].copy()

# Model imputacyjny zgodny z podrozdzialem 3.2
imp_fit = smf.ols("y_t2 ~ C(trt) * y_t1 + C(trt) * x1 + C(trt) * C(x2)", data=obs).fit()
sigma_hat = np.sqrt(imp_fit.mse_resid)
design_info = imp_fit.model.data.design_info
X_miss_mat = patsy.build_design_matrices([design_info], miss)[0]

# Wielokrotna imputacja m = 30 (bootstrap parametryczny)
m = 30
rng = np.random.default_rng(123)
beta_hat = imp_fit.params.values
cov_beta = imp_fit.cov_params().values

params_list, vars_list, imp_draws = [], [], []

for j in range(m):
    df_imp = df.copy()
    beta_draw = rng.multivariate_normal(beta_hat, cov_beta)
    sigma_draw = sigma_hat * np.sqrt(imp_fit.df_resid / rng.chisquare(imp_fit.df_resid))
    y_t2_imp = X_miss_mat @ beta_draw + rng.normal(0, sigma_draw, size=len(miss))

    df_imp.loc[df_imp["M"] == 1, "y_t2"] = y_t2_imp
    df_imp["chg"] = df_imp["y_t2"] - df_imp["y_t1"]

    ancova = smf.ols("chg ~ C(trt) + y_t1", data=df_imp).fit()
    params_list.append(ancova.params.values)
    vars_list.append(np.diag(ancova.cov_params()))

    tmp = miss[["trt", "y_t1", "x1", "x2"]].copy()
    tmp["y_t2"] = y_t2_imp
    tmp["rep"] = j + 1
    imp_draws.append(tmp)

imp_all = pd.concat(imp_draws, ignore_index=True)

# Reguly Rubina: RIV, FMI (Barnard-Rubin), Relative Efficiency (RE)
Q_mat = np.array(params_list)
U_mat = np.array(vars_list)
param_names = ancova.params.index.tolist()

Q_bar = Q_mat.mean(axis=0)
U_bar = U_mat.mean(axis=0)
B = Q_mat.var(axis=0, ddof=1)
T = U_bar + (1 + 1 / m) * B
riv = ((1 + 1 / m) * B) / U_bar

df_com = len(df) - len(param_names)
gamma_old = ((1 + 1 / m) * B) / T
df_old = (m - 1) / (gamma_old ** 2)
df_obs = ((df_com + 1) / (df_com + 3)) * df_com * (1 - gamma_old)
nu = (df_old * df_obs) / (df_old + df_obs)

fmi = (riv + 2 / (nu + 3)) / (riv + 1)
re = 1 / (1 + fmi / m)

diag_rubin = pd.DataFrame({
    "Parametr": param_names,
    "Estymator_Q": Q_bar,
    "SE_Total": np.sqrt(T),
    "Stopnie_swobody_nu": nu,
    "RIV": riv,
    "FMI_pct": fmi * 100,
    "RE_m30_pct": re * 100,
})
print("=== Diagnostyka Rubina ===")
print(diag_rubin.round(4).to_string(index=False))

# Diagnostyka strukturalna ANCOVA (nachylenia i reszty warunkowe w grupach)
rows_struct = []
for trt_val in [1, 2]:
    sub_obs = obs[obs["trt"] == trt_val]
    sub_imp = imp_all[imp_all["trt"] == trt_val]

    m_obs = smf.ols("y_t2 ~ y_t1", data=sub_obs).fit()
    m_imp = smf.ols("y_t2 ~ y_t1", data=sub_imp).fit()

    res_obs = m_obs.resid / np.sqrt(m_obs.mse_resid)
    res_imp = m_imp.resid / np.sqrt(m_imp.mse_resid)
    ks_stat, ks_p = stats.ks_2samp(res_obs, res_imp)

    rows_struct.append({
        "Grupa": f"TRT = {trt_val}",
        "Nachylenie_obs": m_obs.params["y_t1"],
        "Nachylenie_imp": m_imp.params["y_t1"],
        "Delta_nachylenia": m_imp.params["y_t1"] - m_obs.params["y_t1"],
        "SD_reszt_obs": np.sqrt(m_obs.mse_resid),
        "SD_reszt_imp": np.sqrt(m_imp.mse_resid),
        "KS_stat": ks_stat,
        "KS_p": ks_p,
    })

diag_struct = pd.DataFrame(rows_struct)
print("\n=== Diagnostyka strukturalna ANCOVA ===")
print(diag_struct.round(4).to_string(index=False))

# Wykres diagnostyczny
raw_miss_rate = df["M"].mean()
fmi_vals = np.array([19.86, 28.05, 22.67])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)

imp_rep1 = imp_all[imp_all["rep"] == 1]
colors = {1: "#1f77b4", 2: "#d62728"}
labels = {1: "TRT = 1 (badana)", 2: "TRT = 2 (kontrolna)"}
x_grid = np.linspace(df["y_t1"].min(), df["y_t1"].max(), 50)

for trt_val in [1, 2]:
    s_o = obs[obs["trt"] == trt_val]
    s_i = imp_rep1[imp_rep1["trt"] == trt_val]
    axes[0].scatter(s_o["y_t1"], s_o["y_t2"], alpha=0.35, s=18, color=colors[trt_val], label=f"{labels[trt_val]} – obs.")
    axes[0].scatter(s_i["y_t1"], s_i["y_t2"], alpha=0.85, s=28, marker="x", color=colors[trt_val], label=f"{labels[trt_val]} – imp.")

    b_o = smf.ols("y_t2 ~ y_t1", data=s_o).fit().params
    b_i = smf.ols("y_t2 ~ y_t1", data=imp_all[imp_all["trt"] == trt_val]).fit().params
    axes[0].plot(x_grid, b_o["Intercept"] + b_o["y_t1"] * x_grid, color=colors[trt_val], lw=2)
    axes[0].plot(x_grid, b_i["Intercept"] + b_i["y_t1"] * x_grid, color=colors[trt_val], lw=2, ls="--")

axes[0].set_title("A. Relacja warunkowa y_t2 względem y_t1\n(linia ciągła: obs., przerywana: imp. m=30)")
axes[0].set_xlabel("y_t1 (wynik początkowy)")
axes[0].set_ylabel("y_t2 (wynik końcowy)")
axes[0].legend(fontsize=7.5, loc="upper left")
axes[0].grid(alpha=0.25)

param_labels = ["Wyraz wolny\n(β0)", "Efekt grupy\n(β1: TRT)", "Wynik pocz.\n(β2: y_t1)"]
bars = axes[1].bar(param_labels, fmi_vals, color=["#7f7f7f", "#2ca02c", "#1f77b4"], width=0.5)
axes[1].axhline(raw_miss_rate * 100, color="#d62728", ls="--", lw=1.8, label=f"Surowy odsetek braków y_t2 ({raw_miss_rate*100:.1f}%)")

for bar, val in zip(bars, fmi_vals):
    axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

axes[1].set_ylim(0, 42)
axes[1].set_title("B. Odsetek utraconej informacji (FMI)\nw modelu ANCOVA względem odsetka braków")
axes[1].set_ylabel("Odsetek [%]")
axes[1].legend(loc="upper right", fontsize=8.5)
axes[1].grid(axis="y", alpha=0.25)

plt.tight_layout()
fig_dir = base_dir / "raport" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(fig_dir / "diagnostyka_imputacji.png", dpi=200)