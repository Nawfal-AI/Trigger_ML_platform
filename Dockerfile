FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY trigger ./trigger
# Bake a synthetic-data model into the image so the service starts on a fresh cluster.
RUN python -m trigger run && useradd -u 10001 app && chown -R app /app
USER 10001
EXPOSE 8000
CMD ["python", "-m", "trigger", "serve", "--host", "0.0.0.0"]
