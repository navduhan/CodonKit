FROM python:3.12-slim

LABEL org.opencontainers.image.authors="Naveen Duhan"
LABEL org.opencontainers.image.version="1.0.0"
LABEL org.opencontainers.image.title="CodonKit"

RUN apt-get update && apt-get install -y --no-install-recommends \
    fasttree \
    iqtree \
    libcairo2 \
    libffi8 \
    libgdk-pixbuf-2.0-0 \
    libharfbuzz-subset0 \
    libpango-1.0-0 \
    libpangoft2-1.0-0 \
    mafft \
    shared-mime-info \
    trimal \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/codonkit
COPY . .
RUN pip install --no-cache-dir ".[all]"

ENTRYPOINT ["codonkit"]
CMD ["--help"]
