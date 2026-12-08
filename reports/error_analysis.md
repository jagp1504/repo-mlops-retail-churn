# Analyse des erreurs par segment

Diagnostics issus des memes predictions de test figees du seul modele retenu. Aucun reentrainement ni reglage apres ces diagnostics.
Nouveaux clients : tenure observee <= 30 jours ; hors Royaume-Uni : is_uk=0 ; faible frequence : frequency_90d <= 1.
Les segments se chevauchent. Les lignes ne s'additionnent pas ; la tenure peut sous-estimer l'anciennete reelle.

| Segment | Observations | Churn reel | Precision | Rappel | F1 | Faux positifs | Faux negatifs |
|---|---:|---:|---:|---:|---:|---:|---:|
| ensemble | 4324 | 50.46% | 0.653671 | 0.852887 | 0.740107 | 986 | 321 |
| nouveaux_clients | 102 | 48.04% | 0.505155 | 1.000000 | 0.671233 | 48 | 0 |
| hors_royaume_uni | 387 | 47.55% | 0.654008 | 0.842391 | 0.736342 | 82 | 29 |
| faible_frequence | 3505 | 58.06% | 0.656968 | 0.898771 | 0.759079 | 955 | 206 |

Le rappel le plus faible parmi les segments definis concerne **hors_royaume_uni** (84.24%).
Un faux negatif est un client devenu inactif que le modele n'aurait pas cible ; un faux positif est un client
encore acheteur qui aurait recu une action de retention inutile. Ces resultats guident une investigation future,
sans modifier le modele choisi ni consulter les performances de test des autres candidats.

## Interpretation des erreurs observees

Chez les nouveaux clients (102 observations), 97 sont predits inactifs : les 49 churns sont detectes,
mais 48 des 53 clients encore acheteurs sont de faux positifs. Le rappel parfait masque donc une faible precision (50,52 %).
Cet effectif reduit et la tenure censuree imposent une interpretation prudente.
Le segment a faible frequence concentre 955 des 986 faux positifs et 206 des 321 faux negatifs du test.
Il represente aussi 3505 des 4324 observations : les volumes seuls ne prouvent pas un biais ; son F1 vaut 0,759079.
Hors Royaume-Uni, le rappel est de 84,24 % et le F1 de 0,736342 (387 observations), proche du resultat global.
Une future etude pourra examiner les couts des actions inutiles et des churns manques sur de nouvelles donnees.
Ces diagnostics ne servent pas a optimiser le seuil ou a comparer de nouveaux modeles sur ce test deja consulte.
