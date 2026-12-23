
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /mlflow

RUN pip install --no-cache-dir \
    mlflow==3.18.1 \
    psycopg[binary]==3.2.12 \
    sqlalchemy

COPY start.py /mlflow/start.py

RUN mkdir -p /mlflow/artifacts

EXPOSE 5000

CMD ["python", "/mlflow/start.py"]
