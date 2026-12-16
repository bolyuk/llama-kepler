#!/bin/bash
# ptxas 10.2 on PTX from the CUDA 11.8 front end (cuda-mix toolkit): the PTX ISA version line is lowered to 6.5,
# sm_35 code from cicc uses nothing newer. KG_PTXAS_LOG=<file> logs each call.
args=()
tmps=()
for a in "$@"; do
    if [[ "$a" == *.ptx ]]; then
        t=$(mktemp --suffix=.ptx)
        sed -E 's/^\.version [0-9.]+/.version 6.5/' "$a" > "$t"
        args+=("$t"); tmps+=("$t")
    else
        args+=("$a")
    fi
done
[ -n "$KG_PTXAS_LOG" ] && echo "ptxas-10.2 $*" >> "$KG_PTXAS_LOG"
/opt/llm/cuda-10.2/bin/ptxas "${args[@]}"
rc=$?
rm -f "${tmps[@]}"
exit $rc
