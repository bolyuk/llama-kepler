# time per round by draft length: what does switching between 1 and 2 drafts cost?
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH
git checkout -q common tools && git apply /tmp/roundlog.diff && cmake --build build-rig --target llama-server llama-bench llama-cli -j 4 2>&1 | grep -E "error|Built target llama-server$"
eval "$(sed -n '/^R=/p;/^srvm()/,/^}/p' /opt/llm/tmp/i8r/ab117.sh)"
srvm rl-adapt Mix-q4k-mtp-v3.gguf 2 KG_MTP_LOG=1
srvm rl-2 Mix-q4k-mtp-v3.gguf 2 KG_MTP_LOG=1 KG_MTP_ADAPT=0
srvm rl-1 Mix-q4k-mtp-v3.gguf 1 KG_MTP_LOG=1
echo QDONE
