# Microgrid

Projet Python d'étude et d'optimisation d'un micro-réseau résidentiel constitué de plusieurs maisons équipées de compteurs, de modules photovoltaïques et potentiellement de stockages. Le dépôt couvre actuellement la préparation des données de consommation et une ébauche de modèle d'optimisation robuste.

## Contenu du projet

```text
microgrid/
├── codes/
│   ├── datahoushold.py    # Préparation et agrégation des données résidentiels
│   └── modelRO.py         # Ébauche du modèle d'optimisation
├── data/
│   ├── raw/               # Données brutes des ménages et météo
│   └── processed/         # Jeux de données agrégés au pas de 15 minutes
├── results/               # Résultats de simulation et sorties du solveur
├── main.ipynb             # Notebook d'expérimentation
└── README.md
```

## Données

### Données sources

- `data/raw/household_data_15min_singleindex.csv` : données résidentielles à 15 minutes, comprenant notamment les imports réseau, les productions PV et les états de stockage.
- `data/raw/open-meteo-48.82N2.29E43m.csv` : données météo brutes Open-Meteo.
- `data/raw/open-meteo-48.82N2.29E43m-2.csv` : jeu météo complémentaire.

### Données préparées

Le script `codes/datahoushold.py` convertit les compteurs cumulés en puissances moyennes (kW), reconstruit la charge locale et produit les fichiers suivants :

- `data/processed/microgrid_all_15min.csv` : données synchronisées des six maisons.
- `data/processed/microgrid_3houses_15min.csv` : données synchronisées pour les maisons 3, 4 et 6.

Les fichiers traités contiennent notamment un horodatage UTC et une charge en kW par maison.

## Préparation des données

Depuis le dossier `codes/` :

```bash
cd codes
python3 datahoushold.py
```

Le script utilise le bilan suivant pour estimer la charge de chaque maison :

$$
P_{charge} = P_{import\ réseau} + P_{PV} - P_{export\ réseau}
$$

Les puissances négatives sont supprimées et les lignes incomplètes sont retirées lors de la construction du jeu synchronisé.

## Installation

Python 3.10 ou une version plus récente est recommandé.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install pulp pandas highspy
```

Pour utiliser le notebook :

```bash
python3 -m pip install notebook
jupyter notebook main.ipynb
```

## Exécution

Préparer les données agrégées depuis le dossier du projet :

```bash
cd codes
python3 datahoushold.py
cd ..
```

Les bibliothèques PuLP et HiGHS sont installées pour le développement du modèle d'optimisation. Le fichier `codes/modelRO.py` contient actuellement uniquement l'import de PuLP et devra être complété avec les variables, contraintes et fonction objectif du problème.

## Dépendances principales

- `pandas` : lecture, transformation et export des données temporelles.
- `PuLP` : formulation du modèle d'optimisation.
- `HiGHS` / `highspy` : solveur utilisé potentiellement pour résoudre le programme.

## Objectif du projet

Les prochaines étapes pourront inclure :

- modélisation du profil de charge du micro-réseau ;
- modélisation de la production photovoltaïque ;
- modélisation des flux de batterie ;
- optimisation du coût d'achat d'électricité ;
- prise en compte des tarifs dynamiques et des contraintes réseau ;
- simulation sur horizon glissant ;
- comparaison de plusieurs scénarios opérationnels.
