# syntax=docker/dockerfile:1
# CPU-only LMCache server.
#
# Two stages keep the final image to an interpreter, torch, our wheel and the
# wheel's runtime dependencies: compilers, CUDA-free headers and every pip
# cache stay in the build stage. torch is installed from the CPU index in both
# stages and excluded from the dependency list, so pip never pulls the CUDA
# build through a transitive wheel.

ARG PYTHON_VERSION=3.12
# The CPU wheel: the default PyPI build bundles CUDA. Declared globally so both
# stages inherit the value, and re-declared inside each stage because a global
# ARG is only visible to FROM.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

FROM python:${PYTHON_VERSION}-slim AS build

ARG TORCH_INDEX

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake git \
      libgrpc++-dev libprotobuf-dev protobuf-compiler-grpc pkg-config \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

# Build isolation would install the pyproject build pin from PyPI, which is the
# CUDA torch; install the CPU build here and let the wheel build reuse it.
# The optional L2 connectors pull vendor SDKs and are not part of this image.
ARG VERSION=0.0.0
ENV SETUPTOOLS_SCM_PRETEND_VERSION=${VERSION} \
    LMCACHE_SKIP_STORAGE_BACKENDS=1

RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX} \
 && pip install --no-cache-dir ninja "setuptools>=77,<81" setuptools_scm wheel grpcio-tools pybind11 \
 && pip wheel --no-build-isolation --no-deps -w /wheels .

# The native raw data-plane extension: one copy per tensor instead of two, and
# no protobuf/msgpack on the bulk path. Built here so the runtime stage needs
# no compiler, and only the runtime library (not the -dev package).
#
# A ref without cpp/ (the default branch before this lands) builds no extension
# and the client falls back to its Python path, so the same Dockerfile serves
# both.
RUN if [ -d cpp ]; then \
      g++ -O3 -std=c++17 -shared -fPIC -Icpp $(python -m pybind11 --includes) \
          cpp/bindings.cpp \
          -o "cpp/_lmcache_transfer$(python3-config --extension-suffix)" \
          $(pkg-config --cflags --libs grpc++ protobuf) -lpthread \
      && ls -l cpp/_lmcache_transfer*.so ; \
    else \
      echo "cpp/ not present in this ref: building without the native extension" ; \
    fi \
 && mkdir -p /out \
 && if ls cpp/_lmcache_transfer*.so >/dev/null 2>&1; then cp cpp/_lmcache_transfer*.so /out/ ; fi \
 && ls -l /out

# The wheel's runtime dependencies, minus torch (installed separately so it
# comes from the CPU index) and minus extras.
RUN python - <<'PY'
import glob
import zipfile

wheel = glob.glob("/wheels/*.whl")[0]
metadata = next(
    name for name in zipfile.ZipFile(wheel).namelist() if name.endswith("METADATA")
)
lines = zipfile.ZipFile(wheel).read(metadata).decode().splitlines()
keep = []
for line in lines:
    if not line.startswith("Requires-Dist:"):
        continue
    requirement = line.split(":", 1)[1].strip()
    if "extra ==" in requirement:
        continue
    if requirement.lower().startswith("torch"):
        continue
    keep.append(requirement)
with open("/deps.txt", "w", encoding="utf-8") as handle:
    handle.write("\n".join(keep) + "\n")
print(f"{len(keep)} runtime dependencies")
PY

FROM python:${PYTHON_VERSION}-slim AS runtime

ARG TORCH_INDEX

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONDONTWRITEBYTECODE=1 \
    LMCACHE_DISABLE_BANNER=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgrpc++1 libprotobuf32 \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX}

COPY --from=build /deps.txt /tmp/deps.txt
COPY --from=build /wheels /wheels
# Empty when this ref has no cpp/; the runtime step then skips the copy.
COPY --from=build /out /out
RUN pip install --no-cache-dir -r /tmp/deps.txt \
 && pip install --no-cache-dir --no-deps /wheels/*.whl \
 && if ls /out/*.so >/dev/null 2>&1; then \
      cp /out/*.so \
         "$(python -c 'import lmcache.v1.transport as m, os; print(os.path.dirname(m.__file__))')" ; \
    fi \
 && rm -rf /wheels /tmp/deps.txt /out

# A cache server: run unprivileged. Mount /dev/shm and pass --shm-name when the
# local SHM pool is wanted (the workflow summary shows the command).
RUN useradd --system --uid 10001 --home /var/lib/lmcache lmcache \
 && mkdir -p /var/lib/lmcache \
 && chown lmcache:lmcache /var/lib/lmcache
USER lmcache

EXPOSE 5555 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD python -c "import socket;socket.create_connection(('127.0.0.1',5555),3).close()"

ENTRYPOINT ["lmcache", "server"]
CMD ["--host", "0.0.0.0", "--port", "5555", "--http-host", "0.0.0.0", \
     "--http-port", "8080", "--transport", "grpc", \
     "--supported-transfer-mode", "auto", "--eviction-policy", "LRU"]
