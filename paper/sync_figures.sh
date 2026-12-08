#!/bin/zsh
# Copy draft2's Fig. 1 panels from figures/ (gitignored) into paper/img/ (tracked); the other figures come from
# proposal/img (Snakefile PROPOSAL map). Rerun after replotting.
cd "${0:A:h}/.."
typeset -A F=(
  fig1b_coverage             study/coverage.png
  fig1c_example              study/example_response.png
)
for k v in ${(kv)F}; do [[ -f figures/$v ]] && cp figures/$v paper/img/$k.png || echo "[missing] figures/$v"; done
echo "[sync] $(ls paper/img | wc -l | tr -d ' ') figures in paper/img"
