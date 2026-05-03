#!/usr/bin/env bash
# Apply local llama.cpp modifications (sparse KV cache APIs) on top of the
# pinned upstream commit. Run once after `git submodule update --init`.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -e llama.cpp/.git ]; then
  echo "llama.cpp submodule not initialised. Run: git submodule update --init --recursive" >&2
  exit 1
fi

cd llama.cpp
if git apply --check ../sparse_kv_cache.patch 2>/dev/null; then
  git apply ../sparse_kv_cache.patch
  echo "Applied sparse_kv_cache.patch"
else
  if git apply --reverse --check ../sparse_kv_cache.patch 2>/dev/null; then
    echo "sparse_kv_cache.patch already applied (reverse-check passed); nothing to do"
  else
    echo "ERROR: cannot apply sparse_kv_cache.patch cleanly. Resolve manually." >&2
    exit 1
  fi
fi
