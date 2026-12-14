# Prédiction de l'attrition des clients d'un commerce en ligne

**Rapport technique – Livrable 2**

| | |
|---|---|
| Cours | Mise en production et déploiement de solutions IA (MLOps) – Projet intégrateur |
| Modalité | Travail individuel |
| Auteur | Jagpreet Singh (matricule 2581659) |
| Date | Décembre 2026 |
| Dépôt | https://github.com/jagp1504/repo-mlops-retail-churn |

---

## Table des matières

1. [Introduction, contexte, problématique et objectifs](#1-introduction-contexte-problématique-et-objectifs)
2. [Sources de données, licences, formats, volumes et limites](#2-sources-de-données-licences-formats-volumes-et-limites)
3. [Analyse exploratoire et qualité des données](#3-analyse-exploratoire-et-qualité-des-données)
4. [Architecture globale, composants et flux](#4-architecture-globale-composants-et-flux)
5. [Extraction, préparation et Feature Engineering](#5-extraction-préparation-et-feature-engineering)
6. [Modèles, entraînement et optimisation](#6-modèles-entraînement-et-optimisation)
7. [Évaluation, comparaison, erreurs et limites](#7-évaluation-comparaison-erreurs-et-limites)
8. [MLflow, expériences, Registry et versionnage](#8-mlflow-expériences-registry-et-versionnage)
9. [Tests, qualité logicielle et CI/CD](#9-tests-qualité-logicielle-et-cicd)
10. [Déploiement, API et instructions d'utilisation](#10-déploiement-api-et-instructions-dutilisation)
11. [Monitoring, journalisation et observabilité](#11-monitoring-journalisation-et-observabilité)
12. [Data Drift : simulation, détection et résultats](#12-data-drift--simulation-détection-et-résultats)
13. [Conclusion, limites et perspectives](#13-conclusion-limites-et-perspectives)
14. [Installation, configuration et exécution](#14-installation-configuration-et-exécution)
15. [Références](#références)

---

## 1. Introduction, contexte, problématique et objectifs

### 1.1 Contexte

Pour un commerce en ligne, conserver un client coûte moins cher que d'en acquérir un nouveau. La difficulté est que l'entreprise constate souvent trop tard qu'un client a cessé d'acheter : aucun contrat n'est résilié, le client devient simplement silencieux. Le projet s'appuie sur l'historique réel de transactions d'un détaillant en ligne britannique (UCI Online Retail II, décembre 2009 à décembre 2011).

### 1.2 Problématique

> Peut-on prédire, à une date donnée, quels clients actifs risquent de **ne plus acheter dans les 90 jours suivants**, afin que l'entreprise puisse agir avant (offre, rappel, promotion) ?

Il s'agit d'une **classification binaire** : `churn = 1` si le client n'effectue aucun achat dans l'intervalle `[coupure, coupure + 90 jours)`, sinon `0`. Comme le commerce n'a pas d'abonnement, l'attrition est définie de façon opérationnelle comme une **inactivité à 90 jours**, et non comme un départ définitif. Cette nuance est rappelée dans les limites.

### 1.3 Justification de l'approche IA

Une règle simple (« client sans achat depuis plus de 90 jours ») est une première réponse. Elle ignore cependant la fréquence, les montants, la régularité des achats ou les retours. Un modèle supervisé peut combiner ces signaux et produire un **score de risque** permettant de classer les clients par priorité d'action. La règle fixe `recency_days > 90` est conservée comme **référence** : le modèle n'a d'intérêt que s'il la dépasse (section 7).

### 1.4 Objectifs

| Objectif | Réalisation dans le projet |
|---|---|
| Prédire l'inactivité d'un client à 90 jours | Random Forest MLlib retenu, PR-AUC de test 0,737818 contre 0,680002 pour la règle fixe |
| Automatiser l'extraction et la préparation avec Apache Spark | Pipeline Spark/Delta Bronze → Silver → snapshots clients, orchestré par DVC |
| Assurer la traçabilité et la reproductibilité | MLflow (PostgreSQL + MinIO), Model Registry avec alias, DVC, reçus d'expérience |
| Déployer le modèle avec une API et le surveiller | API FastAPI conteneurisée, CI/CD GitHub Actions, journaux JSON structurés, sondes de santé |
| Détecter la dérive des données | Simulation contrôlée de dérive (section 12) |

---

## 2. Sources de données, licences, formats, volumes et limites

### 2.1 Fiche de la source

| Élément | Description |
|---|---|
| Nom et propriétaire | Online Retail II, UCI Machine Learning Repository (auteur : D. Chen) |
| Citation | Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D |
| Licence | CC BY 4.0 (citation et licence vérifiées sur la page officielle le 7 décembre 2026) |
| URL | https://archive.ics.uci.edu/dataset/502/online+retail+ii (archive : `https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip`) |
| Description | Transactions d'un détaillant en ligne du Royaume-Uni, de décembre 2009 à décembre 2011 |
| Format | Archive ZIP (45 622 418 octets) contenant un classeur Excel à deux feuilles : `Year 2009-2010` et `Year 2010-2011` |
| Structure | 8 variables : facture (`Invoice`), code produit (`StockCode`), description, quantité, date, prix unitaire, identifiant client (`Customer ID`), pays |
| Volume | 1 067 371 lignes (525 461 + 541 910) ; 5 942 clients distincts non manquants |
| Période | 2009-12-01 07:45:00 au 2011-12-09 12:50:00 |
| Fréquence de mise à jour | Jeu historique figé (aucune mise à jour) ; accès public sans authentification |
| Intégrité | SHA256 de l'archive fixé dans `configs/pipeline.yaml` : `572e3627…e67bfb` |

### 2.2 Justification du choix

Le jeu est réel, public, sous licence permissive et suffisamment volumineux (plus d'un million de lignes) pour justifier Spark. Il est daté, ce qui permet de construire des coupures temporelles successives et de simuler un déploiement « mois par mois ». Il contient enfin des défauts réels (identifiants manquants, annulations, doublons, codes non marchands) qui rendent la préparation des données non triviale.

### 2.3 Limites, biais et contraintes

- **Identifiants manquants** : 243 007 lignes (22,77 %) n'ont pas de `Customer ID` ; elles ne peuvent pas être rattachées à un client et sont exclues du flux d'achats.
- **Censure à gauche** : le fichier débute le 2009-12-01. Les premières coupures d'entraînement ne disposent que d'environ trois mois d'historique ; l'ancienneté observée sous-estime l'ancienneté réelle.
- **Biais géographique** : le Royaume-Uni représente la très grande majorité des lignes (699 608, contre 15 787 pour l'Allemagne, deuxième pays), d'où une feature binaire `is_uk` plutôt qu'un encodage détaillé des pays.
- **Définition de la cible** : l'inactivité observée à 90 jours ne prouve pas un départ définitif.
- **Données personnelles** : les identifiants clients sont pseudonymes. Les données, modèles et prédictions individuelles restent hors Git ; les rapports ne contiennent que des agrégats.
- **Données synthétiques** : elles ne servent qu'aux tests et à la CI (10 000 lignes) ainsi qu'à la simulation de dérive ; elles ne remplacent jamais les transactions UCI dans les résultats présentés.

---

## 3. Analyse exploratoire et qualité des données

L'exploration est exécutée dans `notebooks/01_exploration.ipynb` (six figures, légendes en français) à partir des mesures Spark de `reports/eda_metrics.json`.

### 3.1 Principales observations

![Figure 1 – Identifiants clients manquants par feuille](../../reports/notebook_preview1.png)

*Figure 1 – Part de `Customer ID` manquant : 107 927 lignes sur 525 461 (2009-2010) et 135 080 sur 541 910 (2010-2011).*

![Figure 2 – Évolution mensuelle des achats valides](../../reports/notebook_preview2.png)

*Figure 2 – Forte saisonnalité : les mois d'octobre et novembre sont les plus actifs (58 717 lignes en novembre 2010, 62 938 en novembre 2011), contre environ 20 000 à 30 000 lignes les autres mois.*

![Figure 3 – Montant mensuel et commandes extrêmes](../../reports/notebook_preview3.png)

*Figure 3 – Le chiffre d'affaires mensuel dépasse 1 million GBP en octobre et novembre ; quelques commandes extrêmes influencent les montants.*

![Figure 4 – Pays les plus représentés](../../reports/notebook_preview4.png)

*Figure 4 – Le Royaume-Uni domine (699 608 lignes), loin devant l'Allemagne (15 787), l'Irlande (15 349) et la France (13 032).*

![Figure 5 – Distribution des quantités](../../reports/notebook_preview5.png)

*Figure 5 – Distribution très asymétrique : 530 860 lignes entre 1 et 10 unités, 286 entre 1 001 et 10 000, et 7 au-delà de 10 000.*

![Figure 6 – Inactivité à 90 jours par jeu temporel](../../reports/notebook_preview6.png)

*Figure 6 – Taux de churn : 52,11 % (train), 62,35 % (validation), 50,46 % (test). La prévalence varie selon la période, ce qui influence la précision et la PR-AUC.*

### 3.2 Règles de qualité et retraits séquentiels

Chaque ligne est attribuée à la **première** règle applicable ; les volumes ne se chevauchent donc pas et se réconcilient exactement (contrôlé par les tests).

| Règle | Avant | Retirées du flux achats | Après |
|---|---:|---:|---:|
| Identifiant client manquant | 1 067 371 | 243 007 | 824 364 |
| Type invalide ou champ obligatoire absent | 824 364 | 0 | 824 364 |
| Prix nul ou négatif | 824 364 | 71 | 824 293 |
| Code hors marchandises (5 chiffres + lettres facultatives) | 824 293 | 3 728 | 820 565 |
| Quantité nulle ou signe incompatible avec la facture | 820 565 | 0 | 820 565 |
| Doublons exacts sur les 8 champs métier normalisés | 820 565 | 26 402 | 794 163 |
| Annulations séparées vers la table des retours | 794 163 | 17 586 | 776 577 |

Résultat : Bronze 1 067 371 lignes, Silver achats **776 577** lignes, retours valides **17 586** lignes, **5 852** clients acheteurs.

### 3.3 Valeurs aberrantes et anomalies préservées

- **Quantités extrêmes** : seuil fixe de 10 000 unités en valeur absolue (7 achats et 2 retours signalés, quantité maximale 80 995). Ces lignes sont **marquées** (`is_quantity_outlier`) mais ni supprimées ni plafonnées : le seuil ne dépend pas du test et préserve les grosses commandes légitimes et leurs annulations.
- **Descriptions** : quatre cellules numériques sont conservées comme texte avec un avertissement JSON ; les descriptions manquantes sont permises car non utilisées comme feature.
- **Codes produits** : le motif retenu exclut les frais, ajustements et codes inconnus (POST, M, D, DOT…). Il peut exclure quelques articles atypiques ; cette hypothèse est documentée comme à auditer avec une expertise métier.
- Les annulations sont comptées en **lignes** (19 494 lignes dans le fichier brut), pas en factures distinctes.

---

## 4. Architecture globale, composants et flux

### 4.1 Diagramme

```mermaid
flowchart LR
    subgraph Source
        A[Archive ZIP UCI<br/>Online Retail II<br/>SHA256 vérifié]
    end
    subgraph DataEng["Data Engineering (Docker, Spark 4.0.1 + Delta 4.0.0)"]
        B[Conversion Excel → Parquet<br/>1 067 371 lignes]
        C[Bronze Delta<br/>colonnes d'origine + provenance]
        D[Silver Delta<br/>achats / retours nettoyés]
        E[Snapshots clients<br/>19 features + label 90 j<br/>train / validation / test]
    end
    subgraph Training["Entraînement (Docker, Spark MLlib)"]
        F[7 candidats<br/>baseline, LR, RF, GBT]
        G[Sélection PR-AUC validation<br/>test unique du gagnant]
    end
    subgraph Tracking["Suivi"]
        H[(MLflow Tracking<br/>PostgreSQL)]
        I[(Artefacts<br/>MinIO)]
        J[Model Registry<br/>retail-churn@champion]
    end
    subgraph Serving["Service"]
        K[Export pyfunc sans Spark<br/>parité ≤ 1e-12]
        L[Registry<br/>retail-churn-api@champion]
        M[API FastAPI<br/>Docker]
    end
    subgraph Obs["Observabilité"]
        N[Journaux JSON + X-Request-ID<br/>sondes live / ready]
        O[Prometheus / Grafana<br/>Evidently]
    end
    A --> B --> C --> D --> E --> F --> G
    G --> H
    G --> I
    G --> J --> K --> L --> M --> N --> O
    DVC[[DVC : download → convert → prepare → train → publish → export_serving]] -.orchestre.-> B
    GH[[GitHub Actions : CI puis CD temporaire GHCR]] -.vérifie.-> M
```

### 4.2 Composants

| Composant | Technologie | Rôle |
|---|---|---|
| Extraction | Python, requests avec réessais | Téléchargement idempotent et vérifié de l'archive, manifeste de provenance |
| Conversion | pandas / PyArrow | Excel (2 feuilles) → Parquet, horodatages en microsecondes pour Spark |
| Préparation | PySpark, Delta Lake | Bronze / Silver / snapshots clients, règles de qualité, features et labels |
| Entraînement | Spark MLlib | Baseline, régression logistique, Random Forest, Gradient Boosted Trees |
| Suivi | MLflow 3.1.3, PostgreSQL 16, MinIO | Paramètres, métriques, artefacts, Registry avec alias |
| Versionnage | Git/GitHub, DVC 3.63.0 | Code, configuration, empreintes des données et pipeline reproductible |
| Service | FastAPI, MLflow pyfunc, Docker | API de prédiction sans JVM, chargement depuis le Registry |
| CI/CD | GitHub Actions, GHCR | Ruff, tests, couverture, build, déploiement de test temporaire |
| Observabilité | Python logging (JSON), sondes de santé ; Prometheus, Grafana, Evidently | Journaux corrélés, métriques, dérive |

### 4.3 Choix d'architecture et compromis

- **Spark exclusivement dans Docker** (Python 3.12, Java 17) : sous Windows, la résolution des JAR Delta échoue lorsque le chemin du cache Maven contient un espace. Plutôt que d'adapter Hadoop/winutils localement, le conteneur offre un environnement Linux stable et identique en CI. Ressources fixées : `local[4]`, driver 4 Go, conteneur limité à 6 Go et 4 CPU.
- **Architecture médaillon Bronze/Silver en Delta** : Bronze conserve la donnée brute et sa provenance (`ingested_at`, `source_sha256`), Silver porte des types explicites et des noms `snake_case`. On peut ainsi rejouer le nettoyage sans retélécharger.
- **Machine de 16 Go** : les services de suivi (MLflow, PostgreSQL, MinIO) et l'API sont arrêtés avant chaque job Spark, puis redémarrés pour publier. C'est plus lent, mais cela évite les erreurs de mémoire ; la liste des services est dans `tools/stack_control.py`.
- **Deux modèles dans le Registry** : `retail-churn` (modèle Spark d'origine, intact) et `retail-churn-api` (export Python servi). Cette séparation allège le service sans perdre la traçabilité vers le modèle entraîné.
- **Sécurité** : secrets aléatoires générés dans `.env` (ignoré par Git), `.env.example` ne contient que des valeurs de remplacement, ports publiés uniquement sur `127.0.0.1`, bucket MinIO privé accessible via le proxy MLflow.

---

## 5. Extraction, préparation et Feature Engineering

### 5.1 Extraction

- URL, empreinte SHA256, nombre de lignes attendu et feuilles sont déclarés dans `configs/pipeline.yaml`.
- Téléchargement avec **3 tentatives**, recul exponentiel (base 1 s) et délai de 60 s ; un checksum incorrect provoque une erreur explicite.
- Une archive déjà présente et valide est réutilisée **sans requête HTTP**. Le manifeste `data/raw/manifest.json` conserve l'URL, l'empreinte, la taille et `verified_at` ; `downloaded_at` reste `null` pour le fichier initial, dont la date de téléchargement n'est pas connue (aucune date inventée).
- Les tests simulent HTTP : cache valide sans réseau, téléchargement réussi, mauvais checksum, réessais, épuisement des tentatives, cache corrompu et archive ambiguë.
- Mesures : vérification SHA256 en 1,107 s ; conversion Excel → Parquet en 226,076 s (pic 621,41 Mio).

### 5.2 Préparation (Bronze, Silver)

- **Bronze** : colonnes d'origine, `source_sheet`, `ingested_at` (UTC), `source_sha256` ; le *column mapping* Delta permet les espaces dans les noms de colonnes.
- **Silver** : normalisation (espaces retirés, StockCode en majuscules) avant déduplication ; validation des types (prix non finis, identifiants ou quantités non entiers et dates illisibles rejetés) ; une facture `C` doit avoir une quantité négative, un achat une quantité positive. Les annulations valides alimentent une table Delta de retours distincte.
- Chaque exécution remplace ses tables ; les comptes par règle sont journalisés en JSON et écrits dans `silver_metrics.json`.

### 5.3 Population et cible

Une **observation** est un couple (client, coupure mensuelle). Un client n'appartient à la population d'une coupure que s'il a au moins un achat Silver dans `[coupure − 365 jours, coupure)` (`active_window_days = 365`).

*Pourquoi ce filtre ?* Sans lui, des clients inactifs depuis plus d'un an étaient répétés à chaque coupure avec un label `churn = 1` quasi certain, ce qui gonfle artificiellement les performances sans intérêt métier. L'effet mesuré est modeste sur le train, mais notable sur la validation et le test :

| Jeu | Observations avant | Churn avant | Observations après | Churn après |
|---|---:|---:|---:|---:|
| train | 34 333 | 52,24 % | 34 223 | 52,11 % |
| validation | 9 705 | 65,84 % | 8 643 | 62,35 % |
| test | 5 224 | 57,20 % | 4 324 | 50,46 % |

Le label vaut 1 en l'absence d'achat dans `[coupure, coupure + 90 jours)`. Une annulation seule ne rend pas le client actif. Les horizons incomplets sont exclus avec avertissement et compteur ; la fin des données est fixée prudemment au 2011-12-09 à minuit.

### 5.4 Features (19 variables)

Chaque feature utilise **strictement** des transactions antérieures à la coupure ; une transaction exactement à la coupure appartient au label, jamais aux features.

| Groupe | Features | Définition |
|---|---|---|
| Récence / ancienneté | `recency_days`, `tenure_days` | Jours calendaires depuis le dernier / premier achat |
| Fréquences | `frequency_30d`, `frequency_90d`, `frequency_180d`, `frequency_365d`, `frequency_lifetime` | Factures distinctes par fenêtre |
| Montants | `monetary_30d`, `monetary_90d`, `monetary_180d`, `monetary_365d`, `monetary_previous_90d` | Somme quantité × prix (0 si aucune transaction) |
| Panier et variété | `avg_basket_value`, `distinct_products` | Montant historique / factures ; StockCodes distincts |
| Régularité | `mean_days_between_purchases`, `std_days_between_purchases` | Moyenne et écart-type des intervalles entre factures |
| Retours | `return_ratio` | Unités retournées / (achetées + retournées) |
| Pays | `is_uk` | 1 si le dernier achat est au Royaume-Uni |
| Tendance | `monetary_trend_90d` | (90 derniers jours − 90 précédents) / (90 précédents + 1 GBP) |

*Encodage et normalisation* : le pays est réduit à une variable binaire (domination du Royaume-Uni) ; la normalisation `StandardScaler` n'est appliquée que dans le pipeline de régression logistique, ajustée sur le train uniquement. Les modèles à base d'arbres n'en ont pas besoin.

### 5.5 Séparation temporelle et prévention de la fuite de données

| Jeu | Coupures | Clients distincts | Observations | Churn |
|---|---|---:|---:|---:|
| train | 11 coupures mensuelles, 2010-03-01 → 2011-01-01 | 4 315 | 34 223 | 52,11 % |
| validation | 2011-05-01, 2011-06-01 | 4 446 | 8 643 | 62,35 % |
| test | 2011-09-01 | 4 324 | 4 324 | 50,46 % |

**Choix et compromis** :
- **Aucun `randomSplit`** : la séparation porte sur le temps, comme en production où l'on prédit le futur à partir du passé. Un même client peut apparaître dans plusieurs jeux, à des dates différentes.
- **Coupures intermédiaires volontairement omises** : le dernier horizon de train se termine le 2011-04-01, avant la validation ; le dernier horizon de validation se termine le 2011-08-30, avant le test. Ainsi, aucun label d'un jeu ne chevauche les features du jeu suivant. Le prix à payer est la perte de quelques mois d'observations.
- La coupure 2011-10-01 figure dans la configuration pour **vérifier son exclusion automatique** : son horizon dépasse la fin des données (1 coupure censurée exclue du test).
- **Test d'absence de fuite** : ajouter des transactions futures ne doit modifier aucune feature ni ajouter de client au passé.
- Poids de classes et scaler sont estimés sur le train uniquement.

Mesures de la préparation : Bronze 37,1 s, Silver 76,3 s, features 269,6 s (pics RSS de 1 352 à 5 650 Mio).

---

## 6. Modèles, entraînement et optimisation

### 6.1 Modèles retenus et justification

| Modèle | Justification |
|---|---|
| Baseline `recency_days > 90` | Règle métier fixe, sans apprentissage : seuil minimal à dépasser |
| Régression logistique (MLlib) | Modèle linéaire interprétable, rapide ; features standardisées |
| Random Forest (MLlib) | Capture les non-linéarités et interactions, robuste aux valeurs extrêmes et aux échelles |
| Gradient Boosted Trees (MLlib) | Boosting souvent performant sur données tabulaires, plus sensible au surapprentissage |

Les données ayant une structure tabulaire de 19 variables, le Deep Learning n'est pas justifié ici. MLlib a été choisi pour rester dans l'écosystème Spark utilisé par la préparation.

### 6.2 Démarche expérimentale

- Tous les ajustements utilisent **uniquement le train** ; graines fixées à 42.
- **Poids de classes équilibrés** calculés sur le train.
- Sorties : probabilité de la classe 1 et seuil fixe de 0,5 (égalité vers la classe 0). Aucun seuil n'est réglé sur le test.
- Les scores de validation portent sur exactement les mêmes observations pour tous les candidats, contrôlées par empreinte (`5932f196…f3f763`).

### 6.3 Optimisation des hyperparamètres

Une petite grille de deux configurations par famille (7 candidats au total) a été retenue pour rester faisable sur une machine de 16 Go : les sept ajustements prennent 147,2 s pour un pic RSS de 2 106,8 Mio.

| Candidat | Paramètres | PR-AUC validation |
|---|---|---:|
| baseline_0 | — | 0,805942 |
| lr_0 | `regParam=0.01, maxIter=60` | 0,831880 |
| lr_1 | `regParam=0.1, maxIter=60` | 0,832451 |
| rf_0 | `maxDepth=4, numTrees=30` | 0,837838 |
| **rf_1** | **`maxDepth=6, numTrees=30`** | **0,845624** |
| gbt_0 | `maxDepth=3, maxIter=25` | 0,819910 |
| gbt_1 | `maxDepth=5, maxIter=25` | 0,816254 |

Une forêt plus profonde améliore la validation, alors qu'un GBT plus profond la dégrade légèrement : c'est un indice de surapprentissage du boosting avec cette taille de grille. Le compromis est assumé : une recherche plus large (validation croisée temporelle, plus d'arbres) reste une perspective.

---

## 7. Évaluation, comparaison, erreurs et limites

### 7.1 Choix de la métrique

La métrique de sélection est la **PR-AUC** (aire trapézoïdale de la courbe précision-rappel exacte, non pondérée ; ce n'est ni l'accuracy ni l'*average precision*). Elle mesure la qualité du **classement** des clients à risque, ce qui correspond à l'usage métier (cibler en priorité les clients les plus à risque), et elle est plus informative que la ROC-AUC quand la prévalence varie. Précision, rappel, F1, ROC-AUC et matrices de confusion sont rapportés en complément.

### 7.2 Comparaison sur la validation

| Modèle | Configuration | PR-AUC | ROC-AUC | Précision | Rappel | F1 |
|---|---|---:|---:|---:|---:|---:|
| baseline | — | 0,805942 | 0,742007 | 0,785699 | 0,699388 | 0,740035 |
| lr | `regParam=0.1` | 0,832451 | 0,786965 | 0,789994 | 0,785303 | 0,787642 |
| **rf** | **`maxDepth=6`** | **0,845624** | **0,797284** | 0,776667 | 0,836333 | 0,805397 |
| gbt | `maxDepth=3` | 0,819910 | 0,779448 | 0,757654 | 0,867879 | 0,809030 |

Matrices de confusion (lignes = classe réelle 0/1, colonnes = prédiction 0/1) : baseline `[[2226, 1028], [1620, 3769]]`, LR `[[2129, 1125], [1157, 4232]]`, RF `[[1958, 1296], [882, 4507]]`, GBT `[[1758, 1496], [712, 4677]]`.

Le GBT a le meilleur F1 au seuil 0,5, mais la plus faible PR-AUC des modèles appris : son avantage dépend du seuil, alors que la PR-AUC évalue le classement sur tous les seuils. Le Random Forest est donc retenu, conformément à la règle fixée **avant** l'expérience.

### 7.3 Test unique du modèle retenu

La configuration gagnante est écrite sur disque **avant** toute lecture des prédictions ou labels de test. Seul ce modèle est évalué sur le test, sans réentraînement sur la validation. Un **reçu persistant** est créé avant l'évaluation : une relance identique réutilise les résultats et une seconde évaluation est refusée.

| Test (4 324 observations, coupure 2011-09-01) | PR-AUC | ROC-AUC | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|
| Règle fixe `recency_days > 90` | 0,680002 | 0,708021 | 0,652391 | 0,719065 | 0,684107 |
| **Random Forest retenu** | **0,737818** | **0,766732** | **0,653671** | **0,852887** | **0,740107** |

Matrice de confusion du test : `[[1156, 986], [321, 1861]]`. La règle fixe a été évaluée après la sélection, à titre **descriptif** seulement : elle n'intervient dans aucune décision et le reçu du champion conserve le même SHA256.

![Courbe précision-rappel du modèle retenu sur le test](../../reports/model_artifacts/selected_test/pr_curve.png)

![Matrice de confusion du modèle retenu sur le test](../../reports/model_artifacts/selected_test/confusion_matrix.png)

### 7.4 Écart validation → test et surapprentissage

La PR-AUC passe de 0,845624 (validation) à 0,737818 (test), la ROC-AUC de 0,797284 à 0,766732. La baisse de prévalence (62,35 % → 50,46 %) explique en partie la baisse de précision et de PR-AUC, mais **pas** celle de la ROC-AUC, insensible à la prévalence : il existe un réel **écart temporel de généralisation**. Aucun hyperparamètre ni seuil n'a été modifié après cette observation, afin de préserver la valeur du test comme estimation honnête.

### 7.5 Importance des variables

![Importance des variables du modèle retenu](../../reports/model_artifacts/selected_test/feature_importance.png)

Les variables les plus importantes (importance native de la forêt) sont `monetary_180d` (0,235), `frequency_180d` (0,232), `frequency_365d` (0,138), `frequency_90d` (0,098) et `std_days_between_purchases` (0,084). L'activité récente sur six mois et la régularité des achats dominent ; `recency_days` seule ne pèse que 0,019, car l'information qu'elle porte est déjà captée par les fenêtres de fréquence. Ces importances ne sont pas comparables entre familles de modèles.

### 7.6 Analyse des erreurs par segment

Diagnostics descriptifs sur les mêmes prédictions de test figées (segments chevauchants) :

| Segment | Observations | Churn réel | Précision | Rappel | F1 | Faux positifs | Faux négatifs |
|---|---:|---:|---:|---:|---:|---:|---:|
| ensemble | 4 324 | 50,46 % | 0,653671 | 0,852887 | 0,740107 | 986 | 321 |
| nouveaux clients (tenure ≤ 30 j) | 102 | 48,04 % | 0,505155 | 1,000000 | 0,671233 | 48 | 0 |
| hors Royaume-Uni | 387 | 47,55 % | 0,654008 | 0,842391 | 0,736342 | 82 | 29 |
| faible fréquence (`frequency_90d` ≤ 1) | 3 505 | 58,06 % | 0,656968 | 0,898771 | 0,759079 | 955 | 206 |

- **Nouveaux clients** : 97 sur 102 sont prédits inactifs ; tous les churns sont détectés, mais 48 des 53 clients encore acheteurs sont de faux positifs. Le rappel parfait masque une faible précision (50,52 %) ; l'effectif réduit et la tenure censurée imposent la prudence.
- **Faible fréquence** : ce segment concentre 955 des 986 faux positifs et 206 des 321 faux négatifs, mais il représente aussi 3 505 des 4 324 observations ; son F1 (0,759) ne révèle pas de biais propre.
- **Hors Royaume-Uni** : rappel le plus faible (84,24 %), mais F1 proche du global.

*Lecture métier* : un faux négatif est un client perdu qui n'aurait pas été ciblé ; un faux positif reçoit une action de rétention inutile. Le modèle privilégie le rappel (0,85), ce qui convient si une action de rétention coûte peu.

### 7.7 Limites et conditions d'utilisation

- Les observations d'un même client à plusieurs coupures ne sont pas indépendantes.
- Le test ne comporte qu'une coupure (2011-09-01) : la stabilité sur plusieurs périodes reste à étudier.
- La saisonnalité (pics d'octobre-novembre) n'est pas modélisée explicitement.
- Le score doit servir à **prioriser** des actions, pas à décider automatiquement d'un traitement individuel. Il n'est valide que pour la population active définie à l'entraînement (contrôlée par l'API, section 10).

---

## 8. MLflow, expériences, Registry et versionnage

### 8.1 Configuration du suivi

- **MLflow 3.1.3**, backend relationnel **PostgreSQL 16**, artefacts dans un bucket **MinIO** privé servi par le proxy MLflow : les clients n'ont pas besoin des secrets S3.
- MinIO est construit depuis une révision fixe du dépôt officiel, avec checksum de l'archive source (les images officielles ayant refusé les téléchargements) ; aucun miroir tiers n'est utilisé.
- SQLAlchemy est verrouillé à 2.0.44 : un test de régression reproduit l'import manquant observé avec la branche 2.1.

### 8.2 Contenu enregistré

L'expérience `retail-churn` contient **sept runs** (un par candidat), avec pour chacun : paramètres, métriques de validation, matrice de confusion, courbe PR, importances, empreintes des données (version DVC `e0cda7d7…dir`, SHA256 des snapshots), commit Git de base et, si le code n'est pas commité, `git_dirty=true` avec l'empreinte SHA256 de la source. Seul le run sélectionné porte des métriques de test.

![Expériences MLflow : comparaison des sept runs](../../reports/screenshots/mlflow_experiments.png)

![Métriques du run sélectionné](../../reports/screenshots/mlflow_selected_run.png)

### 8.3 Model Registry

| Modèle Registry | Version | Alias | Contenu |
|---|---|---|---|
| `retail-churn` | 1 | `champion` | Pipeline Spark rf_1 (run `8503653b…`) |
| `retail-churn-api` | 1 | `champion` | Export pyfunc sans Spark, source `retail-churn` v1 |

![Modèle champion dans le Registry](../../reports/screenshots/mlflow_champion.png)

L'utilisation d'un **alias** (`models:/retail-churn-api@champion`) plutôt que d'un numéro de version découple l'API de la version servie : promouvoir ou revenir en arrière revient à déplacer l'alias. La promotion est idempotente pour un même essai.

**Contrôles d'intégrité** : `tools/verify_tracking.py` confirme sept runs terminés, une validation identique et des métriques de test sur le seul run retenu ; les 24 fichiers du modèle téléchargés depuis MinIO ont le même SHA256 que les originaux.

### 8.4 Versionnage du code, des données et de la configuration

- **Git/GitHub** : code, configuration (`configs/pipeline.yaml`), Dockerfiles, workflows, rapports agrégés. Les données, modèles et `.env` sont exclus.
- **DVC** : `dvc.yaml` décrit six étapes `download → convert → prepare → train → publish → export_serving` ; `dvc.lock` contient les empreintes, le cache et le stockage local (`data/dvc-store`) restent hors Git. Les données restent reconstructibles depuis la source publique.
- **Versions figées** dans les fichiers `requirements*.txt` (un fichier par image).

### 8.5 Identité de l'expérience figée (étape E0)

L'empreinte d'origine de l'entraînement incluait le commit Git et tout le dossier `src/`. Après l'ajout de l'API, chaque commit rendait `dvc repro` impossible : l'étape `train` refusait, à raison, une expérience qu'elle croyait différente. Plutôt que d'effacer le reçu de test (ce qui aurait permis de consulter le holdout une seconde fois), une **identité séparée** (`receipt_identity.json`) ne conserve que ce qui peut changer les modèles ou la mesure du test : liste explicite des fichiers d'entraînement, hash DVC et SHA256 des snapshots, archive source et configuration `training`. L'API, le monitoring et la publication en sont exclus ; un nouveau fichier non classé fait échouer le contrôle.

La migration n'a écrit cette identité qu'après une chaîne de preuves (hash de l'arbre source retrouvé dans l'image d'entraînement, égal au `source_code_sha256` du reçu ; aucun reçu modifié). Résultat mesuré : `dvc status` affiche « Data and pipelines are up to date. » et `dvc repro` saute les 6 étapes, sans ajustement ni nouveau scoring du test.

*Limite* : sur une machine propre, les snapshots Delta régénérés n'ont pas les mêmes octets (journal Delta horodaté) ; une telle reconstruction constitue une nouvelle expérience à traiter explicitement.

---

## 9. Tests, qualité logicielle et CI/CD

### 9.1 Stratégie de tests

| Niveau | Exemples de ce qui est vérifié |
|---|---|
| Extraction | HTTP simulé : cache, checksum, réessais, archive corrompue ou ambiguë ; conversion d'un petit Excel à deux feuilles |
| Préparation (Spark) | Chaque règle de nettoyage, réconciliation des rejets, features, fenêtres, labels, **absence de fuite** (transactions futures sans effet) |
| Modélisation | Métriques recalculées à la main, poids de classes, scaler appris sur train, trois classifieurs et baseline, save/load MLflow, reçu interdisant une seconde évaluation |
| Intégration | Vrais contrôleurs Bronze → Silver → features → entraînement → sélection → publication sur données synthétiques temporaires ; Registry PostgreSQL/MinIO réel |
| Export / service | Parité de l'export, contrat d'entrée (types, bornes, fenêtres cumulatives, population active), codes 422 / 503, journaux |
| Identité E0 | Détection d'un fichier d'entraînement modifié ou non classé |

Les jeux de test sont **exclusivement synthétiques** : ils n'accèdent jamais au holdout réel ni à son reçu. Les tests de régression ont été écrits avant les corrections (par exemple la précision ns/µs des horodatages, les descriptions mixtes, l'ancien chargement bloquant de l'API).

### 9.2 Couverture et qualité

- **Ruff** pour la qualité du code ; `pip check` propre.
- Seuil de couverture **70 %** sur tous les modules `retail_churn`, sans exclusion. La couverture est passée de 51,49 % à 85,01 % en testant les vrais contrôleurs plutôt qu'en abaissant le seuil.

| Exécution | Tests | Couverture |
|---|---:|---:|
| GitHub Actions, étape D (commit `859f1ca8`) | 95 réussis, 0 échec, 0 ignoré | 85,01 % (1 041 instructions) |
| CI locale Docker, étape E0 | 137 réussis | 87,44 % |
| CI locale Docker, étape E1 | 145 réussis | 87,74 % |
| Version finale : GitHub Actions sur `main` (commit `4bd5781`), CI puis CD réussies | 171 collectés et exécutés | ≥ 70 % (seuil bloquant respecté) |
| Version finale : CI locale Docker, même code | 171 réussis, 0 échec | 88,04 % |

CI finale : https://github.com/jagp1504/repo-mlops-retail-churn/actions/runs/49151216208 ; CD finale (publication GHCR puis déploiement de test vérifié) : https://github.com/jagp1504/repo-mlops-retail-churn/actions/runs/49152213627.

![CD finale réussie](../../reports/screenshots/github_cd_final.png)

### 9.3 Pipeline CI (GitHub Actions)

Déclenchée sur chaque *push* et *pull request*, la CI (`.github/workflows/ci.yml`, script `tools/ci_pipeline.py`) :

1. construit les images Docker séquentiellement ;
2. exécute Ruff puis la suite complète avec mesure de couverture ;
3. ajuste une petite forêt sur **10 000 lignes synthétiques**, vérifie la parité de l'export et l'enregistre dans un Registry PostgreSQL/MinIO **isolé** ;
4. démarre l'API et réalise un vrai appel HTTP (`/health`, `/model-info`, `/predict`, refus 422) ;
5. publie les preuves (`preuves-ci`) même en cas d'échec, ainsi que l'artefact `fixture-serving-ci`.

Seuls `data/ci` et `reports/ci` sont montés dans les conteneurs CI : les données et modèles réels ne sont jamais transmis à GitHub.

![Exécution CI réussie sur GitHub Actions](../../reports/screenshots/github_ci_step_d.png)

### 9.4 Livraison continue : cible temporaire GitHub

Après une CI réussie sur un *push* de `main`, le workflow CD (`workflow_run`) :

1. construit l'API et la publie sur **GHCR** (tag lié au commit et `latest`) ;
2. dans un second job, télécharge l'image **par digest SHA256** (référence immuable) et uniquement la fixture synthétique de **cette** exécution CI ;
3. enregistre le pyfunc synthétique dans un MLflow/PostgreSQL/MinIO temporaire, démarre l'API et vérifie `/health`, `/model-info`, `/predict` et le refus 422 ;
4. contrôle que l'identifiant de l'image du conteneur est celui de l'image téléchargée, puis nettoie les services (étape `always`).

Résultat : CD réussie, image `ghcr.io/jagp1504/repo-mlops-retail-churn@sha256:fbc6d550…28a9b7`, identifiant servi identique à l'identifiant attendu.

![Exécution CD réussie sur GitHub Actions](../../reports/screenshots/github_cd_step_d.png)

**Compromis** : un runner GitHub temporaire a été préféré à un serveur permanent ou à un runner personnel exposé. Aucun secret de serveur ni accès SSH n'est requis, et le jeton `GITHUB_TOKEN` ne dispose que des droits utiles à chaque job. En contrepartie, le service s'arrête à la fin du job et n'offre pas d'URL publique permanente ; la démonstration interactive se fait avec l'API locale.

---

## 10. Déploiement, API et instructions d'utilisation

### 10.1 Export sans Spark et contrôle de parité

La forêt Spark retenue est convertie en **MLflow pyfunc pur Python** (`retail-churn-api`). L'image API ne contient ni Spark ni JVM, ce qui réduit sa mémoire (limite 512 Mo) et son temps de démarrage. Les probabilités sont la moyenne des distributions normalisées des feuilles, et le test `<=` des branches reproduit la sémantique Spark.

Avant toute promotion, l'export est comparé au modèle Spark sur **512 observations de validation** (jamais sur le test) : erreur maximale de probabilité **2,2 × 10⁻¹⁶** (seuil 1 × 10⁻¹²) et classes identiques. *Compromis* : l'export ne prend en charge qu'un `VectorAssembler` suivi d'une forêt binaire Spark 4 ; tout autre pipeline échoue explicitement et devra être revalidé lors d'un changement de version ou de famille de modèle.

L'étape DVC `export_serving` (`tools/prepare_serving.py`) rend cette préparation reproductible : `dvc repro` va donc de l'archive brute jusqu'au modèle servi en une seule commande.

### 10.2 Endpoints

| Méthode | Route | Rôle | Codes |
|---|---|---|---|
| GET | `/health/live` | Vivacité : le processus répond (ne dépend jamais du Registry) | 200 |
| GET | `/health/ready` | Disponibilité : modèle chargé, renvoie sa version | 200 / 503 |
| GET | `/health` | Alias de compatibilité de `/health/ready` | 200 / 503 |
| GET | `/model-info` | Nom, version, alias et version source du modèle servi | 200 / 503 |
| POST | `/predict` | Probabilité de churn, label, nom et version du modèle | 200 / 422 / 503 |

### 10.3 Validation des entrées et gestion des erreurs

Le contrat Pydantic exige **exactement les 19 features** (champ supplémentaire refusé). Sont rejetés avec un code **422** : types incorrects (mode strict), valeurs négatives ou non finies, `is_uk` hors {0, 1}, fenêtres non cumulatives (fréquences et montants doivent croître avec la fenêtre) et clients **hors population active** (`frequency_365d < 1` ou `recency_days > tenure_days`), selon la même définition qu'à l'entraînement. Les 42 866 observations réelles de train et de validation respectent ces règles, sans exception. Un modèle indisponible renvoie **503**, et les messages d'erreur ne révèlent ni secret ni détail du backend.

### 10.4 Utilisation

```powershell
docker compose --profile serving up -d api
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post `
  -ContentType application/json -InFile docs/examples/predict.json
```

Exemple de réponse (exemple synthétique `docs/examples/predict.json`, champion version 1) :

```json
{"probability": 0.2710854122254987, "label": 0,
 "model_name": "retail-churn-api", "model_version": "1"}
```

La documentation interactive OpenAPI générée par FastAPI est disponible sur `http://localhost:8000/docs`.

### 10.5 Fiabilité du chargement (étape E1)

Le modèle est chargé **en arrière-plan**, avec un recul exponentiel (1, 2, 4… s, plafonné à 30 s). Le HEALTHCHECK Docker utilise la disponibilité, et `restart: unless-stopped` ne relance le conteneur que si le processus s'arrête : une panne du Registry ne provoque donc pas de boucle de redémarrages.

**Test de panne réel** : MLflow arrêté, conteneur API redémarré, MLflow relancé 20 s plus tard.

| Contrôle | Résultat mesuré |
|---|---|
| `/health/live` pendant la panne | 200 |
| `/health/ready` et `/model-info` pendant la panne | 503 |
| Journal | `model_load_failed` aux essais 1, 2 et 3 (type `MlflowException` seul, délais 1, 2, 4 s) |
| Disponibilité après le retour de MLflow | 11,4 s (chargé à l'essai 4) |
| Redémarrages du conteneur | 0 |
| Smoke après retour | Prédiction identique à l'étape D ; entrée invalide → 422 |

Une première version, qui chargeait le modèle avant de servir, a **échoué** à ce test : le client MLflow réessayait lui-même (7 essais, 120 s par défaut), le démarrage restait bloqué et même la vivacité était injoignable. Elle a été remplacée, et l'image limite désormais le client MLflow (0 réessai, délai 30 s). Le test unitaire correspondant échoue sur l'ancien comportement.

---

## 11. Monitoring, journalisation et observabilité

### 11.1 Journalisation structurée

Tous les composants (pipeline et API) écrivent des événements **JSON sur une ligne**, avec un schéma commun : `timestamp` (UTC), `level`, `component`, `event`, `context`. Les journaux Uvicorn sont redirigés vers ce même format.

| Composant | Événements journalisés (exemples) |
|---|---|
| Extraction / préparation | Téléchargement, vérification, avertissements de conversion, comptes par règle de nettoyage, coupures censurées |
| Entraînement / publication | Ajustements, sélection, évaluation, publication MLflow, temps et pics mémoire |
| API | `service_started`, `service_stopped`, `model_loaded`, `model_load_failed`, `prediction_completed`, `prediction_failed`, `validation_rejected`, `http_request` |

### 11.2 Corrélation des requêtes (étape E2)

- Chaque requête HTTP reçoit un identifiant **`X-Request-ID`** : l'identifiant fourni par le client est repris s'il est valide (8 à 64 caractères alphanumériques ou tirets), sinon un UUID est généré. Une valeur invalide (espaces, saut de ligne, longueur excessive) est remplacée, ce qui empêche l'injection dans les journaux.
- L'identifiant est renvoyé dans l'en-tête de réponse et ajouté (`request_id`) à **tous** les événements émis pendant la requête, ce qui permet de relier une prédiction à son accès HTTP.
- Un événement d'accès `http_request` unique par requête contient la méthode, le **modèle de route** (`/predict`, ou `unmatched` : jamais le chemin brut, qui pourrait contenir un identifiant), le statut, la durée en millisecondes et la version du modèle chargé.
- Les sondes de santé sont journalisées au niveau DEBUG, afin de ne pas noyer les journaux INFO.

### 11.3 Protection des données dans les journaux

- Les erreurs de validation sont journalisées **par champ et par type uniquement** (par exemple `{"field": "features.recency_days", "type": "greater_than_equal"}`) : ni les valeurs ni les messages susceptibles de les reprendre.
- **Aucune valeur de feature** n'atteint les journaux : un test injecte une valeur sentinelle dans des requêtes valides, invalides et mal formées, puis vérifie qu'elle n'apparaît dans aucune ligne.
- Les échecs de chargement et de prédiction ne journalisent que le **type** d'exception, jamais les détails du backend ou des secrets.

### 11.4 Santé du service

La séparation vivacité / disponibilité (section 10.5) fournit les deux signaux de base de la surveillance : processus vivant et modèle prêt. Le test de panne réel a montré que ces signaux distinguent correctement une panne du Registry d'une panne de l'API.

### 11.5 Métriques techniques et métriques du modèle

L'API expose `/metrics` (format Prometheus). Les étiquettes sont bornées : modèle de route (jamais le chemin brut), code de statut, classe prédite, version du modèle et type d'erreur. Les valeurs des clients ne servent jamais d'étiquette ; elles sont seulement agrégées dans des histogrammes à intervalles fixes. Chaque application possède son propre registre de métriques.

| Volet | Métriques exposées |
|---|---|
| Technique | `http_requests_total{method,route,status}`, `http_request_duration_seconds` (histogramme), `http_requests_in_progress`, CPU et mémoire du processus (`process_cpu_seconds_total`, `process_resident_memory_bytes`), `up` |
| Modèle | `predictions_total{label,model_version}`, `prediction_probability` (histogramme), `model_input_recency_days`, `model_input_tenure_days`, `model_input_frequency_90d`, `model_input_monetary_90d` (histogrammes), `model_input_is_uk_total`, `model_info`, `model_loaded` |
| Erreurs | `validation_errors_total{type}`, `model_load_failures_total{error_type}` |

Le profil Compose `monitoring` démarre Prometheus 2.55.1 (collecte toutes les 5 s, rétention 3 jours) et Grafana 11.4.0. La source de données et le tableau de bord sont provisionnés depuis le dépôt ; le tableau de bord est généré par `tools/build_dashboard.py` et un test vérifie que chaque requête PromQL n'utilise que des métriques réellement exposées. `promtool` valide la configuration et les 4 règles d'alerte :

| Alerte | Condition |
|---|---|
| `ApiIndisponible` | `up == 0` pendant 1 min |
| `ModeleNonCharge` | `model_loaded == 0` pendant 1 min |
| `TauxErreursServeurEleve` | plus de 5 % de réponses 5xx sur 5 min |
| `LatencePredictionElevee` | p95 de `/predict` > 500 ms pendant 5 min |

**Test de charge réel** (`tools/load_test.py`) : 8 643 observations de validation rejouées (jamais le test), dont environ 5 % d'entrées volontairement invalides, en trois phases.

| Phase | Débit visé | Requêtes | p50 | p95 | p99 |
|---|---|---|---|---|---|
| Échauffement (60 s) | 2 req/s | 120 | 27 ms | 72 ms | 195 ms |
| Charge stable (240 s) | 15 req/s | 3 600 | 153 ms | 278 ms | 378 ms |
| Pic (60 s) | 40 req/s | 2 400 | 360 ms | 487 ms | 721 ms |

Sur 6 120 requêtes : **aucune erreur 5xx**, les 306 entrées invalides refusées en 422, 5 814 prédictions comptées par Prometheus (égales aux réponses 200). Pic mesuré : 146 Mio de mémoire et 0,49 cœur pour l'API (un seul processus uvicorn, limite de 1 CPU). La latence au pic reste sous le seuil d'alerte de 500 ms au p95 ; l'ajout de processus uvicorn serait la première optimisation au-delà de 40 req/s.

![Tableau de bord Grafana pendant le test de charge](../../reports/screenshots/grafana_dashboard.png)

![Cibles Prometheus](../../reports/screenshots/prometheus_targets.png)

La performance réelle du modèle ne peut pas être mesurée en direct (labels à 90 jours) : le tableau de bord rappelle la référence figée (PR-AUC validation 0,846, test 0,738) et renvoie à l'analyse de dérive hors ligne (section 12). Journaux centralisés : les événements JSON vont sur la sortie standard des conteneurs (`docker compose logs api`) avec l'identifiant de requête ; une centralisation Loki n'a pas été déployée faute de temps, c'est une perspective.

---

## 12. Data Drift : simulation, détection et résultats

### 12.1 Notions

- **Data Drift** : changement de la distribution des features d'entrée.
- **Concept Drift** : changement de la relation entre les features et la cible.
- **Model Performance Drift** : dégradation mesurée des performances, observable seulement lorsque les labels (90 jours plus tard) sont disponibles.

Une dérive des entrées ne prouve pas, à elle seule, une baisse des performances. La définition temporelle de la cible a ici une conséquence pratique : les labels d'une coupure ne sont connus qu'après 90 jours, ce qui retarde toute mesure de performance en production.

### 12.2 Jeu de référence et jeu courant

`tools/export_monitoring_data.py` exporte les 19 features et le label (sans identifiant client ni date) : **référence** = période d'entraînement (34 223 observations, churn 52,1 %), **jeu récent** = période de validation (8 643 observations, churn 62,4 %). Le jeu de test n'est jamais exporté.

Deux analyses sont menées (`tools/drift_report.py`, Evidently 0.7.23, préréglage `DataDriftPreset`, distance de Wasserstein normalisée par feature) :

1. **Dérive réelle** : référence d'entraînement contre période de validation.
2. **Simulation contrôlée** : la période de validation est coupée aléatoirement en deux moitiés. La première sert de référence ; la seconde est laissée intacte (contrôle sans dérive) ou transformée : inflation des montants ×1,5, 50 % des clients britanniques basculés hors UK, perte des clients les plus fidèles (quartile supérieur de `frequency_365d`). Les labels sont conservés, ce qui permet de mesurer l'effet réel sur le champion.

**Règle d'alerte** : alerte si plus de 30 % des features dérivent. Chaque contrôle est journalisé (`drift_checked` ou `drift_alert`, niveau WARNING).

### 12.3 Détection et résultats

| Cas | Features dérivées | Part | Alerte | PR-AUC champion | ROC-AUC |
|---|---|---|---|---|---|
| Réel : entraînement → validation | 11 / 19 | 57,9 % | oui | 0,846 | 0,797 |
| Contrôle sans dérive | 0 / 19 | 0 % | non | 0,850 | 0,803 |
| Inflation des prix ×1,5 | 5 / 19 (montants) | 26,3 % | non | 0,849 | 0,801 |
| Mix pays (UK → hors UK) | 1 / 19 (`is_uk`) | 5,3 % | non | 0,850 | 0,803 |
| Perte des clients fidèles | 14 / 19 | 73,7 % | oui | 0,865 | 0,711 |

Le PR-AUC de 0,846 sur la dérive réelle est identique à celui de la sélection (0,8456), ce qui confirme aussi la fidélité de l'export servi. Les variables les plus dérivées en réel sont `tenure_days` et `recency_days` : les premières coupures d'entraînement ont peu d'historique (le fichier commence en décembre 2009), d'où une ancienneté plus courte que plus tard.

![Rapport Evidently : dérive réelle](../../reports/screenshots/drift_reel_train_vers_validation.png)

### 12.4 Analyse des conséquences et mesures correctives

- **Une dérive des entrées ne prouve pas une baisse de performance** : la dérive réelle déclenche l'alerte, mais le champion garde un PR-AUC de 0,846. À l'inverse, la perte des clients fidèles fait *monter* le PR-AUC (0,865) parce que la proportion de churn augmente, alors que le ROC-AUC, insensible à cette proportion, chute à 0,711 : la capacité à classer les clients se dégrade réellement.
- **Choix du seuil** : l'inflation ×1,5 fait dériver les 5 montants (26,3 %) sans dépasser 30 %. Le seuil global est donc complété par la liste des features dérivées dans le rapport ; un seuil spécifique aux montants serait un ajustement métier.
- **Mesure corrective** : sur alerte, mesurer la performance dès que les labels sont disponibles ; si elle baisse, réentraîner (nouvelle expérience explicite : nouvelles coupures, `dvc repro`, sélection sur validation) et ne promouvoir le nouveau modèle que s'il bat le champion.

**Procédure de promotion et de retour en arrière (démontrée).** Le candidat `rf_0` (déjà entraîné, PR-AUC validation 0,8378, non retenu) a été exporté et enregistré comme version 2 de `retail-churn-api` avec l'alias `challenger`, après une parité Spark/export de 2,2e-16 sur 512 observations de validation, sans réentraînement ni scoring du test. `tools/rollback.py` déplace l'alias `champion`, conserve l'ancien sous `previous_champion`, redémarre l'API et vérifie la version servie :

| Opération | Version servie | Durée | Prédiction de l'exemple |
|---|---|---|---|
| État initial | 1 | — | 0,271085 |
| Promotion `--to 2` | 2 (`rf_0`) | 9,3 s | 0,270059 |
| Retour arrière `--rollback` | 1 | 8,3 s | 0,271085 (identique à l'initial) |

L'historique est conservé dans `reports/rollback_metrics.json`.

---

## 13. Conclusion, limites et perspectives

### 13.1 Bilan

Le projet livre une chaîne complète, de l'archive brute UCI jusqu'à une API conteneurisée :

- un pipeline Spark/Delta reproductible par `dvc repro`, avec des règles de qualité réconciliées et une séparation temporelle sans fuite ;
- une démarche expérimentale disciplinée : sélection sur la validation par PR-AUC, test unique protégé par un reçu, référence fixe battue (PR-AUC 0,737818 contre 0,680002) ;
- un suivi MLflow complet (PostgreSQL + MinIO), un Registry avec alias et des audits d'intégrité ;
- une CI/CD GitHub Actions (171 tests, 88,04 % de couverture en CI locale identique) avec déploiement de test vérifié par digest ;
- une surveillance Prometheus/Grafana validée en charge réelle, une détection de dérive Evidently et une procédure de rollback démontrée ;
- une API robuste aux pannes du Registry, avec des journaux JSON corrélés qui ne divulguent aucune valeur sensible.

### 13.2 Limites

- **Cible** : l'inactivité à 90 jours n'est pas un départ définitif.
- **Évaluation** : une seule coupure de test ; écart temporel de généralisation observé (ROC-AUC 0,797 → 0,767).
- **Données** : censure à gauche des premières coupures, observations non indépendantes, forte domination du Royaume-Uni.
- **Optimisation** : petite grille dictée par une machine de 16 Go ; seuil de décision fixe à 0,5, non relié à un coût métier.
- **Déploiement** : environnement de test GitHub temporaire, sans URL publique permanente.
- **Reproductibilité octet à octet** : les snapshots Delta régénérés sur une machine propre diffèrent (journal horodaté).
- **Registry** : le challenger est un candidat de la même expérience ; aucun réentraînement sur des données plus récentes n'a encore été promu.
- **Observabilité** : journaux JSON sur la sortie des conteneurs, sans centralisation Loki ; pas de métriques de conteneur (cAdvisor) au-delà des métriques du processus.

### 13.3 Perspectives

- Validation temporelle sur plusieurs coupures (*backtesting*) et grille d'hyperparamètres plus large.
- Choix d'un seuil fondé sur le coût d'une action de rétention et d'un churn manqué, défini sur de nouvelles données.
- Variables saisonnières et explicabilité locale (SHAP).
- Rejeu des transactions mois par mois pour simuler la production et mesurer la performance lorsque les labels arrivent.
- Réentraînement déclenché par la dérive, orchestration (Airflow ou Prefect) et déploiement permanent (cloud ou Kubernetes).

---

## 14. Installation, configuration et exécution

### 14.1 Prérequis

- Python ≥ 3.12, Docker Desktop (4 CPU et 6 Go disponibles pour les conteneurs Spark), Git.
- Spark (Python 3.12, Java 17) s'exécute exclusivement dans Docker. Le premier démarrage Spark nécessite un accès Maven pour les JAR Delta.
- Ne pas lancer plusieurs pipelines Spark simultanément sur une machine de 16 Go.

### 14.2 Installation et configuration

Depuis la racine du dépôt (PowerShell) :

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pip install -r requirements-dvc.txt
.venv\Scripts\python.exe tools/create_env.py      # génère .env (secrets aléatoires, ports libres)
docker build -f Dockerfile.spark    -t mlops-retail-churn:spark-poc .
docker build -f Dockerfile.training -t mlops-retail-churn:training .
docker build -f Dockerfile.minio    -t mlops-retail-churn:minio .
docker build -f Dockerfile          -t mlops-retail-churn:api .
```

Paramètres : `configs/pipeline.yaml` (URL et SHA256 des données, réessais, ressources Spark, coupures, horizon, fenêtre active, candidats). Ports dans `.env` : `MLFLOW_PORT` (5000 par défaut), `MINIO_PORT`, `MINIO_CONSOLE_PORT`, `API_PORT` (8000). Reconstruire les images après une modification du code ou de la configuration.

### 14.3 Exécution du pipeline complet

```powershell
.venv\Scripts\python.exe -m dvc repro             # archive brute -> retail-churn-api@champion
.venv\Scripts\python.exe tools/report_training.py
```

Le runner arrête les services de suivi avant Spark, puis les redémarre pour publier. Avec les mêmes entrées, les étapes sont réutilisées et le test n'est jamais réévalué. MLflow est accessible sur `http://localhost:5000`.

### 14.4 Service et démonstration

```powershell
docker compose --profile serving up -d api
.venv\Scripts\python.exe tools/smoke_api.py
Invoke-RestMethod -Uri http://localhost:8000/health/ready
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType application/json -InFile docs/examples/predict.json
```

### 14.5 Tests et CI locale

```powershell
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe tools/ci_pipeline.py     # images, Ruff, tests + couverture, Registry isolé, smoke HTTP
```

### 14.6 Monitoring et dérive

```powershell
docker compose --profile serving --profile monitoring up -d --wait   # API + Prometheus :9090 + Grafana :3000
.venv\Scripts\python.exe tools/load_test.py --scale 0.25              # trafic de validation
.venv\Scripts\python.exe tools/capture_monitoring.py                  # captures Grafana / Prometheus
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe tools/drift_report.py
.venv\Scripts\python.exe tools/rollback.py --to 2                     # puis : --rollback
```

Les étapes complètes, depuis une machine propre, sont dans le README (« Étapes d'exécution »).

---

## Références

- Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. Licence CC BY 4.0. Page : https://archive.ics.uci.edu/dataset/502/online+retail+ii
- Apache Spark MLlib 4.0.1 – Classification et régression : https://spark.apache.org/docs/4.0.1/ml-classification-regression.html
- MLflow 3.1.3 – Tracking server : https://mlflow.org/docs/3.1.3/ml/tracking/server/
- MLflow – Artifact store : https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/
- MLflow – Model Registry et alias : https://mlflow.org/docs/latest/model-registry/
- DVC – Empreintes et cache : https://doc.dvc.org/command-reference/commit
- MinIO – source officielle, licence AGPL-3.0 : https://github.com/minio/minio
- GitHub Actions – déclencheur `workflow_run` : https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_run
- GitHub – `actions/download-artifact` : https://github.com/actions/download-artifact
- FastAPI : https://fastapi.tiangolo.com/
- Docker : https://docs.docker.com/
- Pytest : https://docs.pytest.org/
- Exécutions du projet : CI https://github.com/jagp1504/repo-mlops-retail-churn/actions/runs/49128949783 ; CD https://github.com/jagp1504/repo-mlops-retail-churn/actions/runs/49129878345
