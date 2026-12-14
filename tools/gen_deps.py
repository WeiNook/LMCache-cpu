# SPDX-License-Identifier: Apache-2.0
"""Write a wheel's runtime requirements, minus what a CPU-only server needs.

Used by the Dockerfile. It lives in a file rather than an inline heredoc so the
image can also be built with the classic Docker builder, which does not support
multi-line ``RUN`` blocks.

Every skip below is justified by how the code imports it:
  cufile-python     imported inside gpu_connector/gds_backends (GPUDirect)
  nvtx              try/except in common/utils.py, falls back to a no-op
  transformers      imported lazily by the CLI bench tokenizer
  huggingface-hub   imported lazily by the CLI bench dataset loader
  pytest            a test dependency, not a runtime one
  pyarrow           pulled in by the two bench helpers above
``numba`` is kept: common/token_hasher.py imports ``njit`` at module scope.

Usage:
    python gen_deps.py <wheel-dir> <output-file>
"""

# Standard
import glob
import os
import re
import sys
import zipfile

SKIP_EXACT = {
    "cufile-python",
    "nvtx",
    "transformers",
    "huggingface-hub",
    "pytest",
    "pyarrow",
    # torch declares these for its compiler stack; this server never compiles a
    # graph, and `import torch` plus the full CLI still work without them.
    "sympy",
    "networkx",
    "mpmath",
    # Optional L2 backends (S3 / GCS / Bigtable / Redis) and the tokenizer
    # downloader's extras. Dropped by default so the image carries only what a
    # CPU L1 server needs; set LMCACHE_KEEP_L2=1 to keep them.
    "awscrt",
    "redis",
    "safetensors",
    "google-api-core",
    "google-auth",
    "google-cloud-bigtable",
    "google-cloud-core",
    "google-cloud-monitoring",
    "google-crc32c",
    "googleapis-common-protos",
    "grpc-google-iam-v1",
    "proto-plus",
}

# Anything CUDA-shaped is refused by name, so a transitive requirement cannot
# quietly bring the toolkit back into an image that is supposed to be CPU-only.
# Names are canonicalised first, so one spelling covers nvidia-cublas and
# nvidia_cublas alike; the underscore variants would be dead entries.
SKIP_PREFIXES = ("torch", "nvidia-", "triton", "cupy", "cuda-")

# Keeping the L2 SDKs makes the image ~55 MB larger and is only useful when the
# server is configured with an object-store or Redis tier.
KEEP_L2 = os.environ.get("LMCACHE_KEEP_L2", "").strip() in {"1", "true", "yes"}
L2_PACKAGES = {
    "awscrt",
    "redis",
    "safetensors",
    "google-api-core",
    "google-auth",
    "google-cloud-bigtable",
    "google-cloud-core",
    "google-cloud-monitoring",
    "google-crc32c",
    "googleapis-common-protos",
    "grpc-google-iam-v1",
    "proto-plus",
}


def requirement_name(requirement: str) -> str:
    """Return the canonical package name of a ``Requires-Dist`` value.

    PEP 503 treats ``-``, ``_`` and ``.`` as equivalent, and metadata uses
    whichever the project prefers: lmcache declares ``huggingface_hub`` while
    the skip list spells it ``huggingface-hub``. Comparing the raw strings kept
    that package (and its binary ``hf-xet``) in an image that meant to drop it.
    """
    bare = re.split(r"[<>=!~;\[ ]", requirement, maxsplit=1)[0].strip().lower()
    return re.sub(r"[-_.]+", "-", bare)


def read_requirements(wheel_path: str) -> list[str]:
    """Return every ``Requires-Dist`` line of a wheel, extras included."""
    with zipfile.ZipFile(wheel_path) as archive:
        metadata = next(
            name for name in archive.namelist() if name.endswith("METADATA")
        )
        lines = archive.read(metadata).decode().splitlines()
    return [
        line.split(":", 1)[1].strip()
        for line in lines
        if line.startswith("Requires-Dist:")
    ]


def main(wheel_dir: str, out_path: str) -> int:
    """Write the kept requirements to ``out_path``; return the exit code."""
    wheels = sorted(glob.glob(f"{wheel_dir}/*.whl"))
    if not wheels:
        print(f"no wheel found in {wheel_dir}", file=sys.stderr)
        return 1

    keep: list[str] = []
    dropped: set[str] = set()
    for requirement in read_requirements(wheels[0]):
        if "extra ==" in requirement:
            continue
        name = requirement_name(requirement)
        if KEEP_L2 and name in L2_PACKAGES:
            keep.append(requirement)
        elif name in SKIP_EXACT or name.startswith(SKIP_PREFIXES):
            dropped.add(name)
        else:
            keep.append(requirement)

    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(keep) + "\n")

    print(f"{len(keep)} runtime dependencies")
    print(f"skipped for a CPU-only image: {sorted(dropped)}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
