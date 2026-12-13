# syntax=docker/dockerfile:1
# CPU-only LMCache server. Two stages so the compilers, headers and pip caches
# never reach the final image: it carries an interpreter, torch, our wheel and
# nothing else.

ARG PYTHON_VERSION=3.12
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

FROM python:${PYTHON_VERSION}-slim AS build

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

# Optional L2 connectors (redis, aerospike, ...) pull vendor SDKs and are not
# part of the store this image runs; skipping them keeps the build hermetic.
ARG VERSION=0.0.0
ENV SETUPTOOLS_SCM_PRETEND_VERSION=${VERSION} \
    LMCACHE_SKIP_STORAGE_BACKENDS=1

RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX} \
 && pip wheel --no-cache-dir --no-deps -w /wheels .

FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONDONTWRITEBYTECODE=1 \
    LMCACHE_DISABLE_BANNER=1

RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX}

COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl \
 && rm -rf /wheels

# The store is a cache: run unprivileged, and let /dev/shm be mounted by the
# operator (docker run --shm-size=...) when the local SHM pool is enabled.
RUN useradd --system --uid 10001 --home /var/lib/lmcache lmcache \
 && mkdir -p /var/lib/lmcache \
 && chown lmcache:lmcache /var/lib/lmcache
USER lmcache

EXPOSE 5555 8080

ENTRYPOINT ["lmcache", "server"]
CMD ["--host", "0.0.0.0", "--port", "5555", "--http-host", "0.0.0.0", \
     "--http-port", "8080", "--transport", "grpc", \
     "--supported-transfer-mode", "auto", "--eviction-policy", "LRU"]
