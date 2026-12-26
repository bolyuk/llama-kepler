# 0137 + head A1 with up to two drafts: the full production test, and -c 102400 at depth against the stock head with one draft
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git am -q /opt/llm/tmp/i8r/0137-*.patch || { git am --abort; echo QDONE; exit 1; }; git log --oneline -1; git rev-parse HEAD^{tree}
T=$Q/tmp-Mix-head.gguf; [ -f $T ] || LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib $R/mtp-graft $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf /opt/llm/tmp/pilotA1/mtp-A1.gguf $T 2>&1 | tail -1
MODEL=$T NMAX=2 bash /opt/llm/tmp/i8r/fulltest.sh
