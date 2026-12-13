"""Generate the provisioned Grafana dashboard (French titles) from one readable definition."""
import json
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent.parent / "monitoring/grafana/dashboards/retail-churn.json"
DS = {"type": "prometheus", "uid": "prometheus"}
P95 = 'histogram_quantile({q}, sum by (le) (rate(http_request_duration_seconds_bucket{{route="/predict"}}[1m])))'

# (title, type, width, height, targets [(expr, legend)], unit, extra options)
TECHNIQUE = [
    ("Requetes par seconde (route, statut)", "timeseries", 12, 8,
     [("sum by (route, status) (rate(http_requests_total{route!~\"/health.*|/metrics\"}[1m]))", "{{route}} {{status}}")], "reqps"),
    ("Taux d'erreurs", "timeseries", 12, 8,
     [("sum(rate(http_requests_total{status=~\"5..\"}[1m])) / clamp_min(sum(rate(http_requests_total[1m])), 1e-9)", "5xx (serveur)"),
      ("sum(rate(http_requests_total{status=~\"4..\"}[1m])) / clamp_min(sum(rate(http_requests_total[1m])), 1e-9)", "4xx (entrees refusees)")],
     "percentunit"),
    ("Latence de /predict (p50, p95, p99)", "timeseries", 12, 8,
     [(P95.format(q=0.5), "p50"), (P95.format(q=0.95), "p95"), (P95.format(q=0.99), "p99")], "s"),
    ("Disponibilite", "stat", 6, 8,
     [("up{job=\"retail-churn-api\"}", "API joignable"), ("model_loaded", "Modele charge")], "none"),
    ("Requetes en cours", "stat", 6, 8, [("http_requests_in_progress", "en cours")], "none"),
    ("CPU de l'API", "timeseries", 12, 8,
     [("rate(process_cpu_seconds_total{job=\"retail-churn-api\"}[1m])", "coeurs utilises")], "none"),
    ("Memoire de l'API", "timeseries", 12, 8,
     [("process_resident_memory_bytes{job=\"retail-churn-api\"}", "RSS")], "bytes"),
]
MODELE = [
    ("Predictions par minute (classe predite)", "timeseries", 12, 8,
     [("sum by (label) (rate(predictions_total[1m])) * 60", "classe {{label}}")], "none"),
    ("Repartition des classes predites (periode)", "piechart", 6, 8,
     [("sum by (label) (increase(predictions_total[$__range]))", "classe {{label}}")], "none"),
    ("Version du modele servi", "stat", 6, 8,
     [("model_info", "{{model_name}} v{{model_version}}")], "none"),
    ("Distribution des probabilites predites (periode)", "bargauge", 12, 8,
     [("sum by (le) (increase(prediction_probability_bucket[$__range]))", "<= {{le}}")], "none"),
    ("Probabilite moyenne de churn", "timeseries", 12, 8,
     [("rate(prediction_probability_sum[1m]) / clamp_min(rate(prediction_probability_count[1m]), 1e-9)", "moyenne")],
     "percentunit"),
    ("Entrees : recence et anciennete medianes (jours)", "timeseries", 12, 8,
     [("histogram_quantile(0.5, sum by (le) (rate(model_input_recency_days_bucket[5m])))", "recence mediane"),
      ("histogram_quantile(0.5, sum by (le) (rate(model_input_tenure_days_bucket[5m])))", "anciennete mediane")], "none"),
    ("Entrees : montant 90 jours median et part UK", "timeseries", 12, 8,
     [("histogram_quantile(0.5, sum by (le) (rate(model_input_monetary_90d_bucket[5m])))", "montant 90 j median"),
      ("sum(rate(model_input_is_uk_total{is_uk=\"1\"}[5m])) / clamp_min(sum(rate(model_input_is_uk_total[5m])), 1e-9) * 100",
       "part UK (%)")], "none"),
    ("Erreurs de validation par type", "timeseries", 12, 8,
     [("sum by (type) (rate(validation_errors_total[1m]))", "{{type}}")], "reqps"),
    ("Alertes actives", "table", 12, 8, [("ALERTS{alertstate=\"firing\"}", "{{alertname}}")], "none"),
]
NOTE = ("**Performance du modele.** Les labels de churn arrivent 90 jours apres la prediction : "
        "la performance reelle ne peut pas etre mesuree en direct. Reference figee du champion "
        "(foret aleatoire) : PR-AUC validation 0,846 ; PR-AUC test 0,738 (evaluation unique). "
        "La derive des entrees est analysee hors ligne avec Evidently (etape F).")


def panels():
    result, y, panel_id = [], 0, 1
    for row_title, group in (("Technique", TECHNIQUE), ("Modele", MODELE)):
        result.append({"type": "row", "title": row_title, "id": panel_id, "collapsed": False,
                       "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}})
        panel_id, y, x, row_height = panel_id + 1, y + 1, 0, 0
        for title, kind, width, height, targets, unit in group:
            if x + width > 24:
                x, y = 0, y + row_height
            panel = {"id": panel_id, "type": kind, "title": title, "datasource": DS,
                     "gridPos": {"h": height, "w": width, "x": x, "y": y},
                     "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
                     "targets": [{"refId": chr(65 + i), "datasource": DS, "expr": expr, "legendFormat": legend,
                                  **({"instant": True, "format": "table"} if kind == "table" else {})}
                                 for i, (expr, legend) in enumerate(targets)]}
            if title.startswith("Version du modele"):
                panel["options"] = {"textMode": "name", "colorMode": "none", "graphMode": "none",
                                    "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}}
            if kind == "bargauge":
                panel["options"] = {"orientation": "horizontal", "displayMode": "gradient"}
                for target in panel["targets"]:
                    target.update(format="heatmap", instant=True)
            result.append(panel)
            panel_id, x, row_height = panel_id + 1, x + width, max(row_height, height)
        y += row_height
    result.append({"id": panel_id, "type": "text", "title": "Performance du modele",
                   "gridPos": {"h": 5, "w": 24, "x": 0, "y": y},
                   "options": {"mode": "markdown", "content": NOTE}})
    return result


def dashboard():
    return {"uid": "retail-churn-api", "title": "Prediction du churn - API et modele", "schemaVersion": 39,
            "version": 1, "editable": False, "refresh": "10s", "time": {"from": "now-30m", "to": "now"},
            "timezone": "browser", "tags": ["mlops", "churn"], "panels": panels(), "templating": {"list": []}}


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(dashboard(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(OUTPUT.name)


if __name__ == "__main__":
    main()
