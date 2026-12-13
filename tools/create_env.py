"""Generate local-only credentials without printing them or overwriting existing secrets."""
import secrets
import socket
from pathlib import Path


def available_port(start):
    for port in range(start, start + 100):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("No free local port found")


def fields():
    return {"POSTGRES_PASSWORD": lambda: secrets.token_hex(24), "POSTGRES_PORT": lambda: available_port(55432),
            "MINIO_ROOT_USER": lambda: "mlflow-admin", "MINIO_ROOT_PASSWORD": lambda: secrets.token_hex(24),
            "MINIO_PORT": lambda: available_port(9000), "MINIO_CONSOLE_PORT": lambda: available_port(9100),
            "MLFLOW_PORT": lambda: available_port(5000), "GRAFANA_ADMIN_PASSWORD": lambda: secrets.token_hex(16),
            "GRAFANA_PORT": lambda: available_port(3000), "PROMETHEUS_PORT": lambda: available_port(9090)}


def main(target=None):
    """Create .env, or append only the keys it lacks; existing secrets are never changed or printed."""
    target = Path(target or Path(__file__).resolve().parent.parent / ".env")
    existing = set()
    if target.exists():
        existing = {line.split("=", 1)[0] for line in target.read_text(encoding="utf-8").splitlines() if "=" in line}
    missing = {key: make() for key, make in fields().items() if key not in existing}
    if not missing:
        print("Existing .env preserved.")
        return
    with target.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write("".join(f"{key}={value}\n" for key, value in missing.items()))
    print(f"Added to ignored .env (values not shown): {', '.join(missing)}")


if __name__ == "__main__":
    main()
