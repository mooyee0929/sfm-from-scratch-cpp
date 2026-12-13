#!/usr/bin/env bash
# Download the benchmark data into data/: seven BAL problems and six ETH3D
# undistorted high-res multi-view scenes (about 2.1 GB after extraction).
# Needs curl, bunzip2 and 7za (p7zip).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/data/bal" "$ROOT/data/eth3d"

cd "$ROOT/data/bal"
for p in ladybug/problem-49-7776-pre ladybug/problem-73-11032-pre \
         trafalgar/problem-21-11315-pre trafalgar/problem-50-20431-pre \
         dubrovnik/problem-16-22106-pre dubrovnik/problem-88-64298-pre \
         venice/problem-52-64053-pre; do
  f="$(basename "$p").txt"
  if [ ! -f "$f" ]; then
    curl -sSL "https://grail.cs.washington.edu/projects/bal/data/$p.txt.bz2" | bunzip2 > "$f"
  fi
done

cd "$ROOT/data/eth3d"
for s in ${ETH3D_SCENES:-pipes meadow terrace office relief courtyard}; do
  [ -d "$s" ] && continue
  curl -sSL -o "$s.7z" "https://www.eth3d.net/data/${s}_dslr_undistorted.7z"
  7za x -y -bd "$s.7z" > /dev/null
  rm "$s.7z"
done
