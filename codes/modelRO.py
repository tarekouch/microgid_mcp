from pulp import * 
import pandas as pd
import numpy as np
from codes.params import rho_PV, S, Puissance_max_de_charge_et_decharge, Capacite_batterie



def prix_HP_HC(data):
    """Fonction qui calcule le prix de l'électricité en fonction des heures pleines et creuses."""
    data['prix'] = 0.0
    data.loc[data.index.hour.isin(range(0, 7)), 'prix'] = 0.15  # Heures creuses (00:00 - 07:00)
    data.loc[data.index.hour.isin(range(7, 23)), 'prix'] = 0.20  # Heures pleines (07:00 - 23:00)
    data.loc[data.index.hour.isin(range(23, 24)), 'prix'] = 0.15  # Heures creuses (23:00 - 24:00)
    data['prix_vente']=0.15
    return data

def pulp_to_np(variable_dict,indices):
    """Convertit un dictionnaire de variables Pulp en un tableau NumPy."""
    return np.array([variable_dict[i].varValue for i in indices])

def model_RO(data_household,data_meteo,SOC_initial=0.2*Capacite_batterie):

    data_household = prix_HP_HC(data_household)
    solver = HiGHS(msg=False)  # Interface Python intégrée à PuLP
    prob = LpProblem("Microgrid_Optimization", LpMinimize)

    #Ajout des variables de décision pour chaque pas de temps

    Horizon = len(data_household)
    """
    Puissance_charge_batterie =prob.add_variable_dict("Puisance_charge_batterie",
                                                      range(Horizon), 
                                                      lowBound=0
                                                      )

    Puissance_decharge_batterie =prob.add_variable_dict("Puisance_decharge_batterie",
                                                          range(Horizon), 
                                                          lowBound=0
                                                          )
    """
    Puissance_reseau_charge = prob.add_variable_dict("Puissance_reseau_charge",
                                                      range(Horizon), 
                                                      lowBound=0,
                                                      upBound=Puissance_max_de_charge_et_decharge
                                                      )

    Puissance_reseau_consommee = prob.add_variable_dict("Puissance_reseau_consomme",
                                                          range(Horizon), 
                                                          lowBound=0
                                                          )

    Puissance_batterie_vente = prob.add_variable_dict("Puissance_batterie_vente",
                                                          range(Horizon), 
                                                          lowBound=0,
                                                          upBound=Puissance_max_de_charge_et_decharge
                                                          )

    Puissance_batterie_consommee = prob.add_variable_dict("Puissance_batterie_consommee",
                                                              range(Horizon), 
                                                              lowBound=0,
                                                              upBound=Puissance_max_de_charge_et_decharge
                                                              )

    Puissance_PV_vente = prob.add_variable_dict("Puissance_PV_vente",
                                                          range(Horizon), 
                                                          lowBound=0
                                                          )
    Puissance_PV_consommee = prob.add_variable_dict("Puissance_PV_consommee",
                                                          range(Horizon), 
                                                          lowBound=0
                                                          )
    Puissance_PV_chargee = prob.add_variable_dict("Puissance_PV_chargee",
                                                          range(Horizon), 
                                                          lowBound=0
                                                          )

    Z=prob.add_variable_dict("Z",
                              range(Horizon),
                              lowBound=0,
                              cat=LpBinary)

    SOC = prob.add_variable_dict("SOC", 
                                 range(Horizon),
                                   lowBound=0.1*Capacite_batterie, 
                                   upBound=0.9*Capacite_batterie)


    
    #Ajout de la fonction objectif (minimisation du coût total d'achat d'électricité)
    prob += lpSum(
        data_household['prix'].iloc[t] *
        (Puissance_reseau_charge[t] + Puissance_reseau_consommee[t])
        - data_household['prix_vente'].iloc[t] *
        (Puissance_PV_vente[t] + Puissance_batterie_vente[t])
        for t in range(Horizon)
    )
    production_solaire = data_meteo["gti_wm2"]* rho_PV * S / 1000

    for t in range(Horizon):
        # Équilibre de la charge sur une heure
        prob += (data_household["total_load_kw"].iloc[t] ==
                 Puissance_reseau_consommee[t] +
                 Puissance_batterie_consommee[t] + Puissance_PV_consommee[t]
                 )

        # Production PV disponible sur une heure
        prob += (production_solaire.iloc[t] ==
                 Puissance_PV_vente[t] + Puissance_PV_consommee[t] + Puissance_PV_chargee[t]
                 )

        # Charge ou décharge de batterie, jamais simultanée
        prob += (Puissance_reseau_charge[t] + Puissance_PV_chargee[t] <=
                 Puissance_max_de_charge_et_decharge * Z[t])

        prob += (Puissance_batterie_consommee[t] + Puissance_batterie_vente[t] <=
                 Puissance_max_de_charge_et_decharge * (1 - Z[t]))

        # État de charge sur un pas horaire
        if t == 0:
            prob += (SOC[t] == SOC_initial +
                     (Puissance_reseau_charge[t] + Puissance_PV_chargee[t] -
                      Puissance_batterie_consommee[t] - Puissance_batterie_vente[t])
                     )
        else:
            prob += (SOC[t] == SOC[t-1] +
                     (Puissance_reseau_charge[t] + Puissance_PV_chargee[t] -
                      Puissance_batterie_consommee[t] - Puissance_batterie_vente[t])
                     )
    
    #Résolution du problème d'optimisation
    prob.solve(solver)


    puissance_reseau_charge_np = pulp_to_np(Puissance_reseau_charge, range(Horizon))
    puissance_reseau_consommee_np = pulp_to_np(Puissance_reseau_consommee, range(Horizon))
    puissance_batterie_vente_np = pulp_to_np(Puissance_batterie_vente, range(Horizon))
    puissance_batterie_consommee_np = pulp_to_np(Puissance_batterie_consommee, range(Horizon))
    puissance_PV_vente_np = pulp_to_np(Puissance_PV_vente, range(Horizon))
    puissance_PV_consommee_np = pulp_to_np(Puissance_PV_consommee, range(Horizon))
    puissance_PV_chargee_np = pulp_to_np(Puissance_PV_chargee, range(Horizon))
    SOC_np = pulp_to_np(SOC, range(Horizon))
    production_solaire_np = production_solaire.to_numpy()     

    return (SOC_np, puissance_reseau_charge_np, puissance_reseau_consommee_np,
             puissance_batterie_vente_np, puissance_batterie_consommee_np, 
             puissance_PV_vente_np, puissance_PV_consommee_np, puissance_PV_chargee_np,
             production_solaire_np)



def afficher_resultats(data_household, results):
    """Affiche les résultats du modèle RO avec Plotly sur les dates de data_household."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    (SOC_np,
     puissance_reseau_charge_np,
     puissance_reseau_consommee_np,
     puissance_batterie_vente_np,
     puissance_batterie_consommee_np,
     puissance_PV_vente_np,
     puissance_PV_consommee_np,
     puissance_PV_chargee_np,production_solaire_np) = results
    

    production_PV_reelle = (
    data_household["gti_reel_wm2"].to_numpy()
    * rho_PV
    * S
    / 1000
)

    dates = data_household.index
    horizon = len(dates)

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "État de charge de la batterie",
            "Flux réseau et batterie",
            "Flux photovoltaïque",
            "Consommation totale",
        ),
    )

    fig.add_trace(go.Scatter(x=dates,
                            y=SOC_np[:horizon],
                            mode="lines",
                            name="SOC batterie"),
                            row=1, col=1)
    fig.add_hline(y=0.1 * Capacite_batterie,
                    line_dash="dash",
                    line_color="gray",
                    annotation_text="SOC minimum",
                    row=1, col=1)
    fig.add_hline(y=0.9 * Capacite_batterie, 
                  line_dash="dash", 
                  line_color="gray", 
                  annotation_text="SOC maximum", 
                  row=1, col=1)




    fig.add_trace(go.Scatter(x=dates, 
                            y=puissance_reseau_charge_np[:horizon], 
                            mode="lines",
                            line_shape="hv", 
                            name="Charge batterie depuis réseau"),
                            row=2, col=1)
    fig.add_trace(go.Scatter(x=dates, 
                             y=puissance_reseau_consommee_np[:horizon], 
                             mode="lines",line_shape="hv", name="Consommation réseau"), 
                             row=2, col=1)
    fig.add_trace(go.Scatter(x=dates, 
                             y=puissance_batterie_consommee_np[:horizon], 
                             mode="lines",line_shape="hv", 
                             name="Batterie consommée"), 
                             row=2, col=1)
    fig.add_trace(go.Scatter(x=dates, 
                             y=puissance_batterie_vente_np[:horizon], 
                             mode="lines",line_shape="hv", 
                             name="Batterie vendue"), 
                             row=2, col=1)




    fig.add_trace(go.Scatter(x=dates, 
                             y=puissance_PV_consommee_np[:horizon], 
                             mode="lines",line_shape="hv", 
                             stackgroup="PV",
                             name="PV consommé"), 
                             row=3, col=1)
    fig.add_trace(go.Scatter(x=dates, 
                             y=puissance_PV_chargee_np[:horizon], 
                             mode="lines",line_shape="hv", 
                             stackgroup="PV",
                             name="PV chargé dans batterie"),
                             row=3, col=1)
    fig.add_trace(go.Scatter(x=dates, 
                             y=puissance_PV_vente_np[:horizon], 
                             mode="lines",line_shape="hv",
                             stackgroup="PV", 
                             name="PV vendu"), 
                             row=3, col=1)
    fig.add_trace(go.Scatter(x=dates, 
                             y=puissance_PV_consommee_np[:horizon] + puissance_PV_chargee_np[:horizon] + puissance_PV_vente_np[:horizon],
                             mode="lines",line_shape="hv",
                             name="Production PV totale",
                             line=dict(color="red")),
                             row=3, col=1)
    fig.add_trace(go.Scatter(x=dates, 
                                 y=production_PV_reelle[:horizon],
                                 mode="lines",line_shape="hv",
                                 name="Production PV totale prise directement",
                                 line=dict(color="green")),
                                 row=3, col=1)



    fig.add_trace(go.Scatter(x=dates, 
                                 y=puissance_batterie_consommee_np[:horizon], 
                                 mode="lines",line_shape="hv",
                                 stackgroup="consommation", 
                                 name="Consommation batterie"), 
                                 row=4, col=1)
    fig.add_trace(go.Scatter(x=dates, 
                                     y=puissance_PV_consommee_np[:horizon], 
                                     mode="lines",line_shape="hv",
                                     stackgroup="consommation", 
                                     name="Consommation PV"), 
                                     row=4, col=1)
    fig.add_trace(go.Scatter(x=dates, 
                                     y=puissance_reseau_consommee_np[:horizon], 
                                     mode="lines",line_shape="hv",
                                     stackgroup="consommation", 
                                     name="Consommation réseau"), 
                                     row=4, col=1)
    fig.add_trace(go.Scatter(x=dates, 
                             y=data_household["total_load_kw"].iloc[:horizon],
                             line_shape="hv", mode="lines", 
                             name="Consommation totale", 
                             line=dict(color="red")),
                             row=4, col=1)
    
    

    fig.update_yaxes(title_text="Énergie (kWh)", row=1, col=1)
    fig.update_yaxes(title_text="Puissance (kW)", row=2, col=1)
    fig.update_yaxes(title_text="Puissance (kW)", row=3, col=1)
    fig.update_yaxes(title_text="Puissance (kW)", row=4, col=1)
    fig.update_xaxes(title_text="Date", row=4, col=1)

    fig.update_layout(
        height=900,
        width=1000,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )

    return fig


