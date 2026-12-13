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
# Some mirrors serve a plain file listing rather than a PEP 503 index, which
# --index-url cannot read but --find-links can. Empty means use TORCH_INDEX.
ARG TORCH_FIND_LINKS=
# Hostname of a Debian package mirror. Empty keeps the image's own default,
# which is what a CI runner outside mainland China wants; a build there should
# pass a nearby mirror instead of routing apt through a proxy.
ARG APT_MIRROR=

FROM python:${PYTHON_VERSION}-slim AS build

ARG TORCH_INDEX
ARG TORCH_FIND_LINKS
ARG APT_MIRROR

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

RUN if [ -n "$APT_MIRROR" ]; then \
      for f in /etc/apt/sources.list.d/debian.sources /etc/apt/sources.list ; do \
        if [ -f "$f" ]; then sed -i "s|deb.debian.org|${APT_MIRROR}|g" "$f" ; fi ; \
      done ; \
      printf 'Acquire::http::Proxy "DIRECT";\nAcquire::https::Proxy "DIRECT";\n' \
        > /etc/apt/apt.conf.d/99direct ; \
      echo "apt mirror: ${APT_MIRROR} (direct)" ; \
    fi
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

RUN if [ -n "$TORCH_FIND_LINKS" ]; then \
      pip install --no-cache-dir torch --no-index --find-links "$TORCH_FIND_LINKS" ; \
    else \
      pip install --no-cache-dir torch --index-url "${TORCH_INDEX}" ; \
    fi \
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
          -Wl,-rpath,/opt/lmcache-native \
      && ls -l cpp/_lmcache_transfer*.so ; \
    else \
      echo "cpp/ not present in this ref: building without the native extension" ; \
    fi \
 && mkdir -p /out/lib \
 && if ls cpp/_lmcache_transfer*.so >/dev/null 2>&1; then \
      cp cpp/_lmcache_transfer*.so /out/ \
      && for family in libgrpc++ libgrpc libprotobuf libabsl libgpr libupb \
                      libre2 libcares libaddress_sorting libssl libcrypto libzstd libz ; do \
           cp -a /usr/lib/x86_64-linux-gnu/${family}*.so* /out/lib/ 2>/dev/null || true ; \
         done \
      && echo "collected $(ls /out/lib | wc -l) libraries" ; \
    fi \
 && ls -l /out

# The wheel's runtime dependencies, minus what a CPU-only cache server does not
# need: an image that carries CUDA is both larger and impossible to trust as
# CPU-only, so the split is explicit here rather than left to whatever the
# metadata happens to pull in.
#
# Each skip is justified by how the code imports it:
#   cufile-python      imported inside gpu_connector/gds_backends (GPUDirect)
#   nvtx               try/except in common/utils.py, falls back to a no-op
#   transformers       imported lazily by the CLI bench tokenizer
#   huggingface-hub    imported lazily by the CLI bench dataset loader
#   pytest             a test dependency, not a runtime one
# numba stays: common/token_hasher.py imports njit at module scope.
RUN python - <<'PY'
import glob
import re
import zipfile

SKIP_EXACT = {
    "cufile-python",
    "nvtx",
    "transformers",
    "huggingface-hub",
    "pytest",
    "pyarrow",
}
SKIP_PREFIXES = ("torch", "nvidia-", "nvidia_", "triton", "cupy", "cuda-", "cuda_")

wheel = glob.glob("/wheels/*.whl")[0]
metadata = next(
    name for name in zipfile.ZipFile(wheel).namelist() if name.endswith("METADATA")
)
lines = zipfile.ZipFile(wheel).read(metadata).decode().splitlines()
keep, dropped = [], []
for line in lines:
    if not line.startswith("Requires-Dist:"):
        continue
    requirement = line.split(":", 1)[1].strip()
    if "extra ==" in requirement:
        continue
    name = re.split(r"[<>=!~;\[ ]", requirement, maxsplit=1)[0].strip().lower()
    if name in SKIP_EXACT or name.startswith(SKIP_PREFIXES):
        dropped.append(name)
    else:
        keep.append(requirement)
with open("/deps.txt", "w", encoding="utf-8") as handle:
    handle.write("\n".join(keep) + "\n")
print(f"{len(keep)} runtime dependencies")
print(f"skipped for a CPU-only image: {sorted(set(dropped))}")
PY

FROM python:${PYTHON_VERSION}-slim AS runtime

ARG TORCH_INDEX
ARG TORCH_FIND_LINKS

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONDONTWRITEBYTECODE=1 \
    LMCACHE_DISABLE_BANNER=1

# The gRPC shared libraries come from the build stage rather than a package:
# they are the exact ones the extension was linked against, and the base image's
# package names differ between Debian releases (trixie suffixes them with t64).
RUN if [ -n "$TORCH_FIND_LINKS" ]; then \
      pip install --no-cache-dir torch --no-index --find-links "$TORCH_FIND_LINKS" ; \
    else \
      pip install --no-cache-dir torch --index-url "${TORCH_INDEX}" ; \
    fi

COPY --from=build /deps.txt /tmp/deps.txt
COPY --from=build /wheels /wheels
# Empty when this ref has no cpp/; the runtime step then skips the copy.
COPY --from=build /out /out
COPY --from=build /out/lib /opt/lmcache-native
# Registering the directory with the loader is what makes the *indirect*
# dependencies resolve. The extension's own RUNPATH only covers its direct
# dependencies, and the copied libgrpc++ carries no runpath of its own, so its
# abseil requirements would otherwise be searched only in the system paths.
RUN echo "/opt/lmcache-native" > /etc/ld.so.conf.d/lmcache-native.conf \
 && ldconfig \
 && if ls /opt/lmcache-native/*.so* >/dev/null 2>&1; then \
      ldconfig -p | grep -q "libgrpc" \
      && echo "loader resolves the native libraries from /opt/lmcache-native" ; \
    fi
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
