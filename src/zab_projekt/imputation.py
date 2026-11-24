"""Wspólna funkcja imputacji wielokrotnej dla projektu (MAR i MNAR)."""

import numpy as np
import pandas as pd



def _design(d):
    """Macierz planu modelu imputacyjnego.

    Model: y_t2 ~ y_t1 + trt + x1 + x2 + y_t1 * trt (trt jako zmienna 0/1:
    1 oznacza grupę kontrolną, trt = 2). Zapisany ręcznie, bez formuł.
    """
    trt2 = (d["trt"] == 2).astype(float)
    return pd.DataFrame(
        {
            "const": 1.0,
            "y_t1": d["y_t1"],
            "trt2": trt2,
            "x1": d["x1"],
            "x2": d["x2"].astype(float),
            "y_t1_x_trt2": d["y_t1"] * trt2,
        },
        index=d.index,
    )


def impute(df, m, seed, delta_trt1=0, delta_trt2=0):
    """Tworzy m kompletnych zbiorów danych metodą imputacji wielokrotnej.

    Argumenty:
        df: ramka danych (pandas.DataFrame) z kolumnami y_t1, y_t2, trt, x1,
            x2. Braki mogą być tylko w y_t2. Oryginalna ramka nie jest
            zmieniana. trt ma kody z polecenia: 1 = badana, 2 = kontrolna.
        m: liczba imputacji, czyli ile zbiorów funkcja zwraca.
        seed: ziarno generatora liczb losowych. To samo ziarno i te same dane
            dają te same wyniki.
        delta_trt1: przesunięcie dodawane do UZUPEŁNIONYCH wartości y_t2
            w grupie trt = 1 (w jednostkach y_t2). 0 oznacza scenariusz MAR.
        delta_trt2: to samo dla grupy trt = 2.

    Zwraca:
        Listę m ramek pandas.DataFrame bez braków. W każdej ramce y_t2 ma
        uzupełnione braki, a chg = y_t2 - y_t1.

    Metoda:
        Regresja liniowa y_t2 na y_t1, trt, x1, x2 i interakcji trt x y_t1,
        dopasowana do obserwacji z y_t2. W każdej imputacji losujemy
        wariancję reszt z rozkładu chi-kwadrat i współczynniki z ich
        rozkładu a posteriori (wzory 35-36 z materiałów), a potem dodajemy
        losowy szum normalny.

    Założenia:
        - Wartości zaobserwowane nie są zmieniane.
        - Delta jest dodawana tylko do uzupełnionych wartości y_t2, po
          wylosowaniu imputacji. Losowanie nie zależy od delty, więc przy
          delta_trt1 = 0 i delta_trt2 = 0 wynik odpowiada MAR.
        - chg jest liczone po imputacji.
    """
    if not set(df["trt"].unique()) <= {1, 2}:
        raise ValueError("trt musi mieć kody 1 i 2 (jak w poleceniu).")
    if not set(df["x2"].unique()) <= {0, 1}:
        raise ValueError("x2 musi mieć wartości 0 i 1.")
    if df[["y_t1", "x1", "x2", "trt"]].isna().any().any():
        raise ValueError("Braki są dozwolone tylko w y_t2.")

    rng = np.random.default_rng(seed)

    # podział na obserwacje z y_t2 i bez y_t2
    obs_mask = df["y_t2"].notna()
    obs = df[obs_mask]
    mis = df[~obs_mask]

    # model na obserwacjach z y_t2 (zwykła metoda najmniejszych kwadratów)
    X_obs = _design(obs).to_numpy()
    X_mis = _design(mis).to_numpy()
    y_obs = obs["y_t2"].to_numpy()

    XtX_inv = np.linalg.inv(X_obs.T @ X_obs)
    beta_hat = XtX_inv @ X_obs.T @ y_obs
    reszty = y_obs - X_obs @ beta_hat
    df_resid = len(y_obs) - X_obs.shape[1]
    s2 = (reszty @ reszty) / df_resid  # oszacowanie wariancji reszt
    L = np.linalg.cholesky(XtX_inv)

    # delta zależna od grupy (kody oryginalne)
    delta = np.where(mis["trt"].to_numpy() == 1, delta_trt1, delta_trt2)

    wyniki = []
    for _ in range(m):
        # losowa wariancja reszt i losowe współczynniki
        sigma = np.sqrt(df_resid * s2 / rng.chisquare(df_resid))
        beta = beta_hat + sigma * (L @ rng.standard_normal(len(beta_hat)))
        # przewidywanie + losowy szum, potem delta
        y_imp = X_mis @ beta + sigma * rng.standard_normal(len(mis)) + delta

        out = df.copy()
        out.loc[~obs_mask, "y_t2"] = y_imp
        out["chg"] = out["y_t2"] - out["y_t1"]
        wyniki.append(out)
    return wyniki