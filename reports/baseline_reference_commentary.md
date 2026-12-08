
## Reference fixe ajoutee apres la selection

Cette reference utilise la regle fixee recency_days > 90, sans apprentissage ni
reglage. Le score de classement PR/ROC est recency_days, pas une probabilite.
Elle n'intervient dans aucune selection. Le champion et ses predictions ne sont
pas recalcules ; son recu de test conserve exactement le meme SHA256.
Les identifiants, coupures et labels sont controles identiques pour les deux lignes.

| Test : 4324 observations | PR-AUC | ROC-AUC | Precision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|
| Regle fixe | 0.680002 | 0.708021 | 0.652391 | 0.719065 | 0.684107 |
| Random Forest retenu | 0.737818 | 0.766732 | 0.653671 | 0.852887 | 0.740107 |

Le Random Forest depasse la regle fixe en PR-AUC (0.737818 contre 0.680002). Le Random Forest depasse la regle fixe en ROC-AUC (0.766732 contre 0.708021). Le Random Forest depasse la regle fixe en precision (0.653671 contre 0.652391). Le Random Forest depasse la regle fixe en rappel (0.852887 contre 0.719065).
Cette comparaison est descriptive. Elle ne justifie ni reselection ni reglage sur
ce test deja consulte ; toute nouvelle decision exige des donnees futures distinctes.

Limites supplementaires : le test comporte une seule coupure, le 2011-09-01,
et 4324 observations. La stabilite sur plusieurs periodes reste a etudier.
Le Registry contient pour l'instant une seule version apprise du modele retenu.
L'etape F devra disposer d'au moins deux versions apprises pour demontrer un vrai rollback.
