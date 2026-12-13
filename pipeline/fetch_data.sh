#!/usr/bin/env bash
# Download the open source data used by build.py into data/raw (about 120 MB).
# Each source is pinned to the commit that the published results were built from.
set -euo pipefail
RAW="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$RAW"
cd "$RAW"

clone () {  # name url commit [sparse paths...]
  local name=$1 url=$2 commit=$3; shift 3
  if [ ! -d "$name" ]; then
    if [ $# -gt 0 ]; then
      git clone --filter=blob:none --sparse "$url" "$name"
      git -C "$name" sparse-checkout set "$@"
    else
      git clone "$url" "$name"
    fi
  fi
  git -C "$name" checkout -q "$commit"
}

# Recipes: Ahn et al. 2011 flavor network data (56,498 recipes), repackaged by Pepton21
clone flavor-network https://github.com/Pepton21/flavor-network.git 2499e4ffb27166c5f37ac955178fa9f6330fcc4c
# FlavorDB (Garg et al. 2018), compact CSV repackaging, CC BY-NC-SA 3.0
clone flavordb-molecules https://github.com/LamborLoki/flavordb-molecules.git 0d163cce40908ec1a5a4de5b97cd4be3a25d0b30
# Odor detection thresholds: Abraham et al. 2012, via the Pyrfume data archive
clone pyrfume-data https://github.com/pyrfume/pyrfume-data.git 8054ea98ed675005ec10e67359902f500e4911b0 abraham_2012
# USDA National Nutrient Database for Standard Reference, Release 28 (public domain)
clone usda-sqlite https://github.com/alyssaq/usda-sqlite.git 1e457b599af101ce463a195867574eba16c81acb
echo "Raw data ready in $RAW"
