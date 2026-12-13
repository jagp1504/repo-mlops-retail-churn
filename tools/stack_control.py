"""Service lifecycle only: which project Compose profiles must be stopped before Spark.

Kept outside tools/run_stage.py on purpose: run_stage.py is a DVC dependency of every stage,
while this list (memory budget on a 16 GB machine) never influences data or models.
"""
SPARK_CONFLICT_PROFILES = ("serving", "monitoring")


def stop_spark_conflicts(run, docker, *compose_args):
    args = [docker, "compose", *compose_args]
    for profile in SPARK_CONFLICT_PROFILES:
        args += ["--profile", profile]
    run(args + ["stop"])
