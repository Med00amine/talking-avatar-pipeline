#!/usr/bin/env bash
# Builds the three image stages in order; finished stages are reused (pass --force to rebuild them).
set -euo pipefail
cd "$(dirname "$0")"
FORCE=${1:-}
build() {  # tag file
  if [ "$1" != "avatar-poc:musetalk15" ] && [ "$FORCE" != "--force" ] && docker image inspect "$1" >/dev/null 2>&1; then
    echo "== $1 already built, skipping"; return; fi
  echo "== Building $1"; docker build -f "$2" -t "$1" .
}
build avatar-poc:deps docker/Dockerfile.deps
build avatar-poc:tools docker/Dockerfile.tools
build avatar-poc:musetalk15 Dockerfile
