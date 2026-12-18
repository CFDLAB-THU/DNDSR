#!/usr/bin/env bash
# Regenerate JSON Schema files for all solver variants.
#
# Usage:
#   cd <project_root>
#   bash cases/update_schemas.sh [build_dir] [--check] [solver ...]
#
# The build directory defaults to "build". With --check, compare against
# the tracked files and fail if a schema differs or an executable is missing.

set -euo pipefail

BUILD_DIR="${1:-build}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if (( $# )); then
    shift
fi
check=0
if [[ "${1:-}" == --check ]]; then
    check=1
    shift
fi

VARIANTS=(euler euler3D eulerSA eulerSA3D euler2EQ euler2EQ3D eulerEX eulerEX3D cauchy)
if (( $# )); then
    VARIANTS=("$@")
fi
if (( check )); then
    tmp="$(mktemp)"
else
    tmp="$(mktemp "${SCRIPT_DIR}/.schema.XXXXXX")"
fi
trap 'rm -f -- "$tmp"' EXIT

for v in "${VARIANTS[@]}"; do
    exe="${BUILD_DIR}/app/${v}.exe"
    out="${SCRIPT_DIR}/${v}_schema.json"
    if [[ ! -x "$exe" ]]; then
        if (( check )); then
            echo "FAIL $v: $exe not found or not executable" >&2
            exit 1
        fi
        echo "SKIP $v: $exe not found or not executable" >&2
        continue
    fi
    if ! mpirun -np 1 "$exe" --emit-schema | grep -v '^JSON:' > "$tmp"; then
        echo "FAIL $v: schema export failed" >&2
        exit 1
    fi
    if (( check )); then
        if ! cmp -s "$out" "$tmp"; then
            diff -u --label "$(basename "$out") (tracked)" "$out" --label "$(basename "$out") (generated)" "$tmp" || true
            echo "FAIL $v: regenerate with bash cases/update_schemas.sh $BUILD_DIR $v" >&2
            exit 1
        fi
        echo "  $v schema is current"
    else
        chmod 644 "$tmp"
        mv "$tmp" "$out"
        echo "  $v -> $(basename "$out")"
    fi
done

echo "Done."
