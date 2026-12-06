import pandas as pd



def load_data_household(data="../data/raw/household_data_15min_singleindex.csv",path_processed="../data/processed/microgrid_all_15min.csv") -> None:
    """Charge les données brutes de consommation et production PV des 6 maisons, 
    reconstruit les puissances instantanées (kW) et sauvegarde un fichier CSV synchronisé."""

    df = pd.read_csv(data)
    df["utc_timestamp"] = pd.to_datetime(df["utc_timestamp"])
    df = df.set_index("utc_timestamp")

    # 1. Conversion globale de tous les compteurs cumulés (kWh) en puissance (kW)
    num_cols = df.select_dtypes(include="number").columns
    df_kw = (df[num_cols].diff() * 4).where(lambda x: x >= 0)

    # 2. Reconstruction de la charge (load_kw) pour les 6 maisons
    loads = {}
    pvs = {}

    for i in range(1, 7):
        h = f"DE_KN_residential{i}"
        imp = df_kw[f"{h}_grid_import"]
        pv = df_kw[f"{h}_pv"] if f"{h}_pv" in df_kw else 0.0
        exp = df_kw[f"{h}_grid_export"] if f"{h}_grid_export" in df_kw else 0.0

        # Bilan énergétique exact au point de raccordement
        loads[f"house_{i}_load_kw"] = (imp + pv - exp).clip(lower=0)
        if f"{h}_pv" in df_kw:
            pvs[f"house_{i}_pv_kw"] = pv.clip(lower=0)

    df_loads = pd.DataFrame(loads)
    df_pvs = pd.DataFrame(pvs)

    # 3. Audit de couverture par maison (nombre de jours valides)
    print("=== COUVERTURE PAR MAISON ===")
    for col in df_loads.columns:
        valid = df_loads[col].dropna()
        print(f"{col:18s} : {len(valid):6d} pas 15 min ({len(valid)/96:5.1f} jours) | {valid.index.min()} -> {valid.index.max()}")

    # 4. Extraction de tous les pas de temps où toutes les maisons sont synchronisées (pas de NaN)
    trio_cols = [
        "house_1_load_kw","house_2_load_kw","house_3_load_kw", "house_4_load_kw","house_5_load_kw", "house_6_load_kw"
    ]
    df_trio = pd.concat([df_loads, df_pvs], axis=1)[trio_cols].dropna()
    df_trio["total_load_kw"] = df_trio[["house_1_load_kw","house_2_load_kw","house_3_load_kw", "house_4_load_kw","house_5_load_kw", "house_6_load_kw"]].sum(axis=1)

    # Agrégation horaire : moyenne des charges sur les quatre pas de 15 minutes
    hourly_cols = ["house_1_load_kw","house_2_load_kw","house_3_load_kw", "house_4_load_kw","house_5_load_kw", "house_6_load_kw","total_load_kw"]
    hourly_counts = df_trio[hourly_cols].resample("1h").count()
    df_trio = df_trio[hourly_cols].resample("1h").mean()
    df_trio = df_trio.where(hourly_counts >= 4).dropna()

    print(f"\n===  COMPLET (Maisons 1,2,3, 4,5, 6 synchronisées) ===")
    print(f"Durée commune : {len(df_trio)} pas horaires ({len(df_trio)/24:.1f} jours) | {df_trio.index.min()} -> {df_trio.index.max()}")

    df_trio.to_csv(path_processed)

