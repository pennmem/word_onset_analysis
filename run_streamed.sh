#!/bin/zsh
# compute.py over the whole cohort when the bipolar EEG (FR1+catFR1+pyFR, ~680 GB) doesn't fit on disk: per batch
# of subjects, download -> data check + events -> compute.py for each tag -> delete the batch's raw EEG.
# Results are cached per session; the plot stages (Snakefile) only read them. Called by the Snakefile's compute rule.
# Resumable: each tag's finished batches are listed in <scratch>/logs/stream_done_<tag>.txt (after a compute.py
# VERSION bump, move them aside); a batch is downloaded only if some tag still needs it.
#   SIM_TAGS="real hg_null" caffeinate -is zsh run_streamed.sh [batch_size]
# SIM_TAGS: real and/or simulation tags (default real). WORKERS: compute.py workers (default 6; ~3-6 GB each).
# STREAM_SUBJECTS: only these subjects.
cd "${0:A:h}"
PY=~/.venvs/phase_viz/bin/python; B=${1:-10}; TAGS=(${=SIM_TAGS:-real})
ROOT=$($PY -c "from project_paths import SCRATCH_DIR; print(SCRATCH_DIR)" 2>/dev/null | tail -1)
CACHE=$($PY -c "from project_paths import get; print(get('bids_cache'))" 2>/dev/null | tail -1)
export CML_AUTO_APPROVE=1
mkdir -p $ROOT/logs
done_file () { echo $ROOT/logs/stream_done_$1.txt }
for t in $TAGS; do touch $(done_file $t); done
drop_raw () { find $CACHE/ds004789 $CACHE/ds004809 $CACHE/ds004865 -name "*acq-bipolar*_ieeg.*" ! -name "*.json" -delete 2>/dev/null }
retry () { local k; for k in 1 2 3; do "$@" && return 0; echo "[stream] retry $k: $*"; sleep 120; done; return 1 }   # local: the batch loop uses $i

retry $PY prepare_sessions.py --setup-only || exit 1   # session listing (network)
SUBS=(${=STREAM_SUBJECTS:-$($PY -c "import pandas as pd; print(' '.join(sorted(pd.read_csv('$ROOT/sess_list_df_initial.csv')['sub'].unique())))")})
echo "[stream] ${#SUBS} subjects, batches of $B, tags: $TAGS"
for ((i = 1; i <= ${#SUBS}; i += B)); do
  batch=(${SUBS[$i,$((i + B - 1))]})
  todo=(); for t in $TAGS; do grep -qx "$batch" $(done_file $t) || todo+=($t); done
  (( ${#todo} )) || continue
  echo "[stream] $(date +%H:%M) batch $(( (i - 1) / B + 1 )): $batch (tags: $todo)"
  retry $PY prepare_sessions.py --subjects $batch --workers 3 || continue   # downloads this batch
  for t in $todo; do
    S=(); [[ $t != real ]] && S=(--simulation-tag $t)   # array: zsh does not word-split
    CML_DATA_SOURCE=local $PY compute.py --workers ${WORKERS:-6} --subjects $batch $S \
      && echo "$batch" >> $(done_file $t)   # the batch only: other sessions have no EEG
  done
  drop_raw
done
drop_raw
