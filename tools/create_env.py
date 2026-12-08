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


def main():
    target = Path(__file__).resolve().parent.parent / ".env"
    if target.exists():
        print("Existing .env preserved.")
        return
    fields = {"POSTGRES_PASSWORD": secrets.token_hex(24), "POSTGRES_PORT": available_port(55432),
              "MINIO_ROOT_USER": "mlflow-admin", "MINIO_ROOT_PASSWORD": secrets.token_hex(24),
              "MINIO_PORT": available_port(9000), "MINIO_CONSOLE_PORT": available_port(9100),
              "MLFLOW_PORT": available_port(5000)}
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("".join(f"{key}={value}\n" for key, value in fields.items()))
    print("Created ignored .env with random secrets and available localhost ports.")


if __name__ == "__main__":
    main()
