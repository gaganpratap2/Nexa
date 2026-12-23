
import os
import sys

from sqlalchemy.engine import URL

database_url = URL.create(
    drivername="postgresql+psycopg",
    username=os.environ["MLFLOW_DB_USER"],
    password=os.environ["MLFLOW_DB_PASSWORD"],
    host="postgres",
    port=5432,
    database=os.environ["MLFLOW_DB_NAME"],
)

command = [
    "mlflow",
    "server",
    "--host", "0.0.0.0",
    "--port", "5000",
    "--backend-store-uri", database_url.render_as_string(
        hide_password=False
    ),
    "--artifacts-destination", "/mlflow/artifacts",
    "--serve-artifacts",
]

os.execvp(command[0], command)
