from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error,r2_score
import xgboost as xgb
from pvlib.solarposition import get_solarposition


def load_data_meteo(filepath="../data/raw/open-meteo-48.82N2.29E43m-2.csv") -> pd.DataFrame:
    """Charge les données météo Open-Meteo (GTI, WMO) et les indexe par timestamp UTC."""
    df = pd.read_csv(filepath,skiprows=3)
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")
    df = df.rename(columns={"global_tilted_irradiance_instant (W/m²)": "gti_wm2", "temperature_2m (°C)": "temp_c", "weather_code (wmo code)": "wmo_code"})
    df = df.resample("1h").mean(numeric_only=True)
    df["gti_wm2"] = df["gti_wm2"].interpolate(method="time").clip(lower=0.0)
    df["temp_c"] = df["temp_c"].interpolate(method="time")

    if "wmo_code" in df.columns:
        df["wmo_code"] = df["wmo_code"].ffill().bfill()

    print("===  DATASET METEO HORAIRE ===\n", df.head(3), "\n", df.tail(3))
    return df


def map_wmo_to_regime(wmo_series: pd.Series) -> pd.Series:
    """Regroupe les codes WMO Open-Meteo en 5 régimes de ciel (1=clair -> 5=pluie)."""
    conditions = [
        wmo_series == 0,
        wmo_series.isin([1, 2]),
        wmo_series == 3,
        wmo_series.isin([45, 48]),
        wmo_series >= 51,
    ]
    return pd.Series(np.select(conditions, [1, 2, 3, 4, 5], default=3), index=wmo_series.index)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construit les variables explicatives pour des données météo horaires."""
    X = pd.DataFrame(index=df.index)

    # 1. Encodage cyclique de l'heure et du jour de l'année
    hour_float = df.index.hour + df.index.minute / 60.0
    day_of_year = df.index.dayofyear
    

    times = pd.DatetimeIndex(df.index)
    if times.tz is None:
        times = times.tz_localize("UTC")

    elevation = get_solarposition(
        times,
        latitude=48.82,
        longitude=2.29,
    )["apparent_elevation"]

    X["is_daytime"] = (elevation.to_numpy() > 0).astype(int)

    X["sin_hour"] = np.sin(2 * np.pi * hour_float / 24.0)
    X["cos_hour"] = np.cos(2 * np.pi * hour_float / 24.0)
    X["sin_doy"] = np.sin(2 * np.pi * day_of_year / 365.25)
    X["cos_doy"] = np.cos(2 * np.pi * day_of_year / 365.25)

    # 2. Lags horaires passés de l'irradiance GTI
    for lag in [1, 2, 4, 8, 24, 48]:
        X[f"gti_lag_{lag}"] = df["gti_wm2"].shift(lag)

    # 3. Dynamique récente, en observations horaires
    X["gti_diff_1h"] = X["gti_lag_1"] - X["gti_lag_1"].shift(1)
    X["gti_roll_mean_1h"] = X["gti_lag_1"].rolling(1).mean()
    X["gti_roll_mean_3h"] = X["gti_lag_1"].rolling(3).mean()
    X["gti_roll_max_24h"] = X["gti_lag_1"].rolling(24).max()

    # 4. Régime météo passé/présent
    wmo_column = "weather_code" if "weather_code" in df.columns else "wmo_code"
    if wmo_column in df.columns:
        regime = map_wmo_to_regime(df[wmo_column])
        X["sky_regime_t"] = regime
        X["sky_regime_lag_4"] = regime.shift(4)

    X = X.dropna()
    return X


def train_forecaster(df_train: pd.DataFrame,
                    horizon: int = 24,
                    n_estimators: int = 150,
                    max_depth: int = 18,
                    ) -> dict:
    """Entraîne le Random Forest et retourne un bundle (modèle + métadonnées)."""


    X = build_features(df_train)
    Y = df_train["gti_wm2"]

    valid_mask = X.notna().all(axis=1) & Y.notna()

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X.loc[valid_mask], Y.loc[valid_mask])

    return {
        "model": model,
        "horizon": horizon,
        "feature_cols": X.columns.tolist(),
    }


def predict_gti(bundle: dict, df_history: pd.DataFrame) -> float:
    """Prédit GTI à l'heure suivante à partir d'un historique horaire."""
    X = build_features(df_history)
    x_last = X[bundle["feature_cols"]].iloc[[-1]]
    gti_pred = bundle["model"].predict(x_last)[0]
    return float(np.clip(gti_pred, 0.0, None))


def evaluate_forecaster(bundle: dict, df_test: pd.DataFrame) -> dict[str, float]:
    """Calcule RMSE et MAE sur le jeu de test."""
    X = build_features(df_test)
    Y = df_test["gti_wm2"]

    valid_mask = X.notna().all(axis=1) & Y.notna()
    Y_pred = np.clip(bundle["model"].predict(X.loc[valid_mask, bundle["feature_cols"]]), 0.0, None)

    return {
        "rmse_wm2": float(root_mean_squared_error(Y.loc[valid_mask], Y_pred)),
        "mae_wm2": float(mean_absolute_error(Y.loc[valid_mask], Y_pred)),
        "r2": float(r2_score(Y.loc[valid_mask], Y_pred)),
    }


def save_forecaster(bundle: dict, filepath = "models/solar_rf.joblib") -> None:
    """Sauvegarde le dictionnaire modèle + métadonnées sur disque."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    print(f"Modèle sauvegardé dans : {path} ({path.stat().st_size / 1e6:.1f} Mo)")


def load_forecaster(filepath= "models/solar_rf.joblib") -> dict:
    """Recharge le dictionnaire modèle depuis le disque."""
    return joblib.load(filepath)


def train_forecaster_xgb(df_train: pd.DataFrame,
                         horizon: int = 24,
                         n_estimators: int = 300,
                         max_depth: int = 6,
                         learning_rate: float = 0.05,
                         ) -> dict:
    """Entraîne XGBoost pour prévoir le GTI avec les caractéristiques horaires."""
    X = build_features(df_train)
    Y = df_train.loc[X.index, "gti_wm2"]

    valid_mask = X.notna().all(axis=1) & Y.notna()
    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X.loc[valid_mask], Y.loc[valid_mask])

    return {
        "model": model,
        "horizon": horizon,
        "feature_cols": X.columns.tolist(),
    }


def predict_gti_xgb(bundle: dict, df_history: pd.DataFrame) -> float:
    """Prédit le GTI du prochain pas horaire avec le modèle XGBoost."""
    X = build_features(df_history)
    x_last = X[bundle["feature_cols"]].iloc[[-1]]
    gti_pred = bundle["model"].predict(x_last)[0]
    return float(np.clip(gti_pred, 0.0, None))


def evaluate_forecaster_xgb(bundle: dict, df_test: pd.DataFrame) -> dict[str, float]:
    """Évalue XGBoost avec RMSE, MAE et R²."""
    X = build_features(df_test)
    Y = df_test.loc[X.index, "gti_wm2"]

    valid_mask = X.notna().all(axis=1) & Y.notna()
    Y_pred = np.clip(
        bundle["model"].predict(X.loc[valid_mask, bundle["feature_cols"]]),
        0.0,
        None,
    )

    return {
        "rmse_wm2": float(root_mean_squared_error(Y.loc[valid_mask], Y_pred)),
        "mae_wm2": float(mean_absolute_error(Y.loc[valid_mask], Y_pred)),
        "r2": float(r2_score(Y.loc[valid_mask], Y_pred)),
    }


def save_forecaster_xgb(bundle: dict, filepath="models/solar_xgb.joblib") -> None:
    """Sauvegarde le bundle XGBoost sur disque."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    print(f"Modèle XGBoost sauvegardé dans : {path} ({path.stat().st_size / 1e6:.1f} Mo)")


def load_forecaster_xgb(filepath="models/solar_xgb.joblib") -> dict:
    """Recharge le bundle XGBoost depuis le disque."""
    return joblib.load(filepath)



