# Qualite des donnees - Etape B

## Comptage sequentiel des regles

Une ligne est attribuee a sa premiere regle applicable. Les volumes ne se chevauchent pas.
Les annulations valides sont conservees dans une table distincte, pas detruites.

| Regle | Avant | Retirees du flux achats | Apres |
|---|---:|---:|---:|
| Identifiant client manquant | 1067371 | 243007 | 824364 |
| Type invalide ou champ obligatoire absent | 824364 | 0 | 824364 |
| Prix nul ou negatif | 824364 | 71 | 824293 |
| Code hors marchandises (5 chiffres + lettres facultatives) | 824293 | 3728 | 820565 |
| Quantite nulle ou signe incompatible avec la facture | 820565 | 0 | 820565 |
| Doublons exacts sur les 8 champs metier normalises | 820565 | 26402 | 794163 |
| Annulations separees vers la table des retours | 794163 | 17586 | 776577 |

Bronze : **1067371** lignes. Silver achats : **776577**.
Retours valides : **17586** lignes. Clients acheteurs : **5852**.

## Valeurs extremes et validation

Seuil fixe : |quantite| > 10000 unites.
Achats signales : 7 ; retours signales : 2.
Ces lignes sont conservees et marquees `is_quantity_outlier` ; aucune borne n'est apprise sur le futur.
Quantite maximale des achats : 80995 ; minimum des retours : -80995.
Les types invalides, prix non finis, champs date/facture/code/pays absents et identifiants non entiers
sont rejetes explicitement. Les descriptions manquantes sont permises (non utilisees comme feature).
Les doublons excluent source_sheet et metadonnees d'ingestion ; une copie est gardee.
Le motif des codes marchandises conserve les suffixes alphabetiques et exclut frais, ajustements et codes inconnus.
Il peut aussi exclure des articles atypiques : limite documentee, a revoir avec une expertise metier.
Les nombres par regle sont visibles dans les logs JSON et `silver_metrics.json`.

## Observations temporelles

Population active : au moins un achat Silver dans [coupure - 365 jours, coupure).
Un client peut apparaitre a plusieurs coupures et dans plusieurs jeux. Une observation = (client, coupure).
Les clients distincts des jeux ne s'additionnent donc pas. Aucune separation aleatoire.
Le label vaut 1 sans achat dans [coupure, coupure + 90 jours), sinon 0.

| Jeu | Coupures | Clients distincts | Observations | Churn |
|---|---|---:|---:|---:|
| train | 2010-03-01, 2010-04-01, 2010-05-01, 2010-06-01, 2010-07-01, 2010-08-01, 2010-09-01, 2010-10-01, 2010-11-01, 2010-12-01, 2011-01-01 | 4315 | 34223 | 52.105309% |
| validation | 2011-05-01, 2011-06-01 | 4446 | 8643 | 62.351036% |
| test | 2011-09-01 | 4324 | 4324 | 50.462535% |

Les fenetres de labels du train finissent avant la premiere coupure de validation ;
celles de validation finissent avant le test. Les coupures censurees sont exclues et comptees.
La derniere date exploitable est traitee de facon conservative a minuit.
Ce taux mesure une inactivite a 90 jours, pas une resiliation definitive.

## Temps et memoire observes

| Etape | Temps (s) | Pic RSS agrege (MiB) |
|---|---:|---:|
| bronze | 37.139 | 1352.19 |
| silver | 76.346 | 5650.38 |
| features | 269.633 | 3270.57 |
| eda | 11.328 | 3261.17 |

RSS de Python et descendants (JVM), echantillonne toutes les 50 ms. Le pic inclut la memoire
deja allouee par la session partagee ; les etapes ne sont pas lancees dans des JVM distinctes.
Voir `docs/decisions.md` pour les definitions et `notebooks/01_exploration.ipynb` pour les figures.
Source : Chen, D. (2012), Online Retail II, UCI, https://doi.org/10.24432/C5CG6D, CC BY 4.0.

## Population active : avant / apres

Le filtre configurable active_window_days=365 exclut les clients deja inactifs depuis plus d'un an.
Les features des clients retenus utilisent tout l'historique observe, sans tronquer leur anciennete a 365 jours.

| Jeu | Observations avant | Churn avant | Observations apres | Churn apres |
|---|---:|---:|---:|---:|
| train | 34333 | 52.235459% | 34223 | 52.105309% |
| validation | 9705 | 65.842349% | 8643 | 62.351036% |
| test | 5224 | 57.197550% | 4324 | 50.462535% |

Les premieres coupures de train disposent seulement d'environ trois mois d'historique.
La fenetre active de 365 jours ne peut pas etre verifiee avant le debut du fichier (2009-12-01).
La tenure observee est plafonnee par ce debut : elle sous-estime l'anciennete reelle des clients.
