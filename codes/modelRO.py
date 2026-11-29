from pulp import * 
import pandas as pd
import numpy as np




"""Paramètres du modèle d'optimisation
"""


rho_PV = 0.2  # Rendement de conversion PV (kWc -> kW)
S = 10  # Surface de panneaux PV (m²)

Puissance_max_de_charge_et_decharge = 5  # Puissance maximale de charge et décharge de la batterie (kW)
Capacite_batterie = 50  # Capacité de la batterie (kWh)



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

def model_RO(data_household,data_meteo,ret):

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
    prob += lpSum(data_household['prix'].iloc[t] * (Puissance_reseau_charge[t] +Puissance_reseau_consommee[t]) +
                   data_household['prix_vente'].iloc[t] * (Puissance_PV_vente[t] + Puissance_batterie_vente[t])
                   for t in range(Horizon)) 


    for t in range(Horizon):
        #Contraintes d'équilibre énergétique pour chaque pas de temps
        prob += (data_household["total_load_kw"].iloc[t] == 
                 Puissance_reseau_consommee[t] +
                 Puissance_batterie_consommee[t] + Puissance_PV_consommee[t]
                 )

        prob += (data_meteo["gti_wm2"].iloc[t] * rho_PV * S /1000== 
                 Puissance_PV_vente[t] + Puissance_PV_consommee[t] + Puissance_PV_chargee[t]
                 )

        #Charge et decharge de la batterie ne peuvent pas se produire simultanément
        prob += (Puissance_reseau_charge[t] + Puissance_PV_chargee[t] <= 
                 Puissance_max_de_charge_et_decharge*Z[t])
        
        prob += (Puissance_batterie_consommee[t] + Puissance_batterie_consommee[t] <= 
                         Puissance_max_de_charge_et_decharge*(1-Z[t]))

        # Contraintes de l'état de charge (SOC) de la batterie
        if t == 0:
            prob += (SOC[t] == 0.2 * Capacite_batterie + 
                     ((Puissance_reseau_charge[t] + Puissance_PV_chargee[t])- 
                      (Puissance_batterie_consommee[t] + Puissance_batterie_consommee[t])) * 0.25
                     )
        else:
            prob += (SOC[t] == SOC[t-1] + 
                     ((Puissance_reseau_charge[t] + Puissance_PV_chargee[t])- 
                    (Puissance_batterie_consommee[t] + Puissance_batterie_consommee[t])) * 0.25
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

    return SOC_np, puissance_reseau_charge_np, puissance_reseau_consommee_np, puissance_batterie_vente_np, puissance_batterie_consommee_np, puissance_PV_vente_np, puissance_PV_consommee_np, puissance_PV_chargee_np



def afficher_resultats(data_household, results):
    """Affiche les résultats du modèle RO sur les dates de data_household."""
    import matplotlib.pyplot as plt

    (SOC_np,
     puissance_reseau_charge_np,
     puissance_reseau_consommee_np,
     puissance_batterie_vente_np,
     puissance_batterie_consommee_np,
     puissance_PV_vente_np,
     puissance_PV_consommee_np,
     puissance_PV_chargee_np) = results

    dates = data_household.index
    horizon = len(dates)

    fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)

    axes[0].plot(dates, SOC_np[:horizon], label="SOC batterie", color="tab:blue")
    axes[0].axhline(0.1 * Capacite_batterie, color="gray", linestyle="--", label="SOC minimum")
    axes[0].axhline(0.9 * Capacite_batterie, color="gray", linestyle="--", label="SOC maximum")
    axes[0].set_ylabel("Énergie (kWh)")
    axes[0].set_title("État de charge de la batterie")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(dates, puissance_reseau_charge_np[:horizon], label="Charge batterie depuis réseau")
    axes[1].plot(dates, puissance_reseau_consommee_np[:horizon], label="Consommation réseau")
    axes[1].plot(dates, puissance_batterie_consommee_np[:horizon], label="Batterie consommée")
    axes[1].plot(dates, puissance_batterie_vente_np[:horizon], label="Batterie vendue")
    axes[1].set_ylabel("Puissance (kW)")
    axes[1].set_title("Flux réseau et batterie")
    axes[1].legend(ncol=2)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(dates, puissance_PV_consommee_np[:horizon], label="PV consommé")
    axes[2].plot(dates, puissance_PV_chargee_np[:horizon], label="PV chargé dans batterie")
    axes[2].plot(dates, puissance_PV_vente_np[:horizon], label="PV vendu")
    axes[2].set_ylabel("Puissance (kW)")
    axes[2].set_xlabel("Date")
    axes[2].set_title("Flux photovoltaïque")
    axes[2].legend(ncol=2)
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(dates, data_household["total_load_kw"].iloc[:horizon], label="Consommation totale", color="tab:red")
    axes[3].set_ylabel("Puissance (kW)")
    axes[3].set_xlabel("Date")
    axes[3].set_title("Consommation totale")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()

    return fig, axes

















