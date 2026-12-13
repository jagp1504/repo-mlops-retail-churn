# Validation de l'etape E - deploiement et observabilite

Rapport tenu a jour pendant l'etape E. Chaque section indique ce qui a ete mesure
reellement ; aucune donnee de test n'est utilisee et aucun modele n'est reentraine.

## E0 - Reproduction DVC en une commande

| Controle | Resultat mesure |
|---|---|
| `dvc status` | « Data and pipelines are up to date. » |
| `dvc repro` | 6 etapes sur 6 sautees (download a export_serving) |
| Etape `train` via le runner | experience figee reutilisee, aucun ajustement, aucun scoring du test, aucun conteneur lance |
| Recus d'entrainement et de test | octets identiques (SHA256 du recu de test inchange) |
| Etape `export_serving` | meme foret, parite 2,2e-16 sur 512 observations de validation, Registry version 1 |
| Sorties DVC | seul `receipt_identity.json` ajoute a `data/models` ; toutes les empreintes de sortie inchangees |
| CI locale (Docker, Python 3.12) | 137 tests reussis, 0 ignore, couverture 87,44 % (seuil 70 %) |

L'identite de l'experience et sa migration sont decrites dans `docs/decisions.md`
(section « Identite de l'experience figee »).

## E1 - Fiabilite de l'API

Scenario reel : MLflow arrete, conteneur API redemarre, MLflow relance 20 s plus tard.

| Controle | Resultat mesure |
|---|---|
| `/health/live` pendant la panne | 200 |
| `/health/ready` et `/model-info` pendant la panne | 503 |
| Journal | `model_load_failed` essais 1, 2, 3 avec type d'erreur seul et delai 1, 2, 4 s |
| Disponibilite apres le retour de MLflow | 11,4 s, chargement a l'essai 4 |
| Redemarrages du conteneur | 0 |
| Smoke apres retour | prediction de l'exemple synthetique identique a l'etape D, entree invalide 422 |
| Population active (contrat) | 42 866 observations train/validation reelles conformes, aucune exception |
| CI locale (Docker, Python 3.12) | 145 tests reussis, 0 ignore, couverture 87,74 %, smoke HTTP avec vivacite |

La premiere version (chargement avant de servir) a echoue a ce test : la vivacite
etait injoignable. Elle a ete remplacee ; le test unitaire correspondant echoue sur
l'ancien comportement. Preuves : `reports/e1_api_reliability_metrics.json`.

## E2 - Correlation des journaux

| Controle | Resultat |
|---|---|
| X-Request-ID valide | conserve, renvoye dans la reponse et present dans chaque ligne JSON de la requete |
| X-Request-ID absent ou invalide | remplace par un UUID (5 cas testes, dont injection de saut de ligne) |
| Journal d'acces | `http_request` : modele de route, statut, duree, version ; sondes de sante en DEBUG |
| Rejets de validation | `validation_rejected` : champ et type seulement |
| Valeurs des features | jamais journalisees (test avec une valeur sentinelle, requetes valides, invalides et JSON mal forme) |

## E3 a E6 - Metriques, Prometheus, Grafana et test de charge

| Controle | Resultat mesure |
|---|---|
| `promtool check config` | SUCCESS, 4 regles d'alerte |
| Cibles Prometheus | `retail-churn-api` et `prometheus` UP |
| Tableau de bord | provisionne, 16 panneaux de donnees (7 techniques, 9 modele) et une note, requetes verifiees par test contre les metriques exposees |
| Test de charge (validation, ~5 % invalides) | 6 120 requetes, 0 erreur 5xx, 306/306 invalides refusees en 422 |
| Latence p95 de /predict | 72 ms (2 req/s), 278 ms (15 req/s), 487 ms (40 req/s) |
| Ressources de l'API | pic 146 Mio, 0,49 coeur |
| Coherence | 5 814 predictions comptees par Prometheus = 5 814 reponses 200 |

Preuves : `reports/load_test_metrics.json`, `reports/screenshots/grafana_dashboard.png`,
`prometheus_targets.png`, `prometheus_alerts.png`. Non realise : centralisation Loki et
cAdvisor (journaux sur la sortie des conteneurs, metriques du processus seulement).

## F - Derive, challenger et retour arriere

| Cas | Part derivee | Alerte | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| Reel : train -> validation | 57,9 % (11/19) | oui | 0,846 | 0,797 |
| Controle sans derive | 0 % | non | 0,850 | 0,803 |
| Inflation des prix x1,5 | 26,3 % (5/19) | non | 0,849 | 0,801 |
| Mix pays UK -> hors UK | 5,3 % (1/19) | non | 0,850 | 0,803 |
| Perte des clients fideles | 73,7 % (14/19) | oui | 0,865 | 0,711 |

Challenger : candidat `rf_0` (deja entraine) enregistre en version 2, parite 2,2e-16 sur
512 observations de validation, aucun reentrainement, test non utilise.
Promotion v1 -> v2 en 9,3 s puis retour v2 -> v1 en 8,3 s ; la prediction de l'exemple revient
exactement a sa valeur initiale. Preuves : `reports/drift/drift_summary.json`,
`reports/challenger_registry_metrics.json`, `reports/rollback_metrics.json`.
