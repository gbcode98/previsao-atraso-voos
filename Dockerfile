# A API com o modelo que está no repositório. Não precisa dos dados brutos.
FROM python:3.12-slim

# O LightGBM usa a biblioteca de paralelismo do sistema.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 VOOS_RAIZ=/app
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"
COPY modelos ./modelos

RUN useradd --no-create-home voos
USER voos

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/saude', timeout=4)"]
CMD ["voos", "api", "--host", "0.0.0.0"]
