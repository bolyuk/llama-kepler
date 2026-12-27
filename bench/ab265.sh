# A5: how many different experts do 3 neighbouring tokens use? llama-imatrix with bench/exunion.diff on code and on prose. Only a count, no speed. Layer split: imatrix cannot read a tensor that is split over the cards
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; W=/opt/llm/tmp/exu; mkdir -p $W
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git apply /opt/llm/tmp/i8r/exunion.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-imatrix > /tmp/ab265-build.txt 2>&1 || { grep -E "rror:" /tmp/ab265-build.txt; git checkout -q -- .; echo "BUILD FAILED"; echo QDONE; exit 1; }
cat src/llama-grammar.cpp src/llama-sampler.cpp | head -c 60000 > $W/code.txt; cat README.md docs/build.md docs/development/HOWTO-add-model.md docs/multimodal.md 2>/dev/null | head -c 60000 > $W/docs.txt
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib
for f in code docs; do echo "$f: $(env CUDA_DEVICE_ORDER=PCI_BUS_ID KG_XR=0 build-rig/bin/llama-imatrix -m /opt/llm/models/qwen4/tmp-Mix-head.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm layer -ts 50/50 -fa 1 -c 512 -ub 512 --chunks 8 -f $W/$f.txt -o $W/$f.dat 2>&1 | tee $W/$f.log | grep EXU | tail -1)"; done
tail -2 $W/code.log | cut -c1-200; rm -f $W/*.dat; git checkout -q -- .; date +%T; echo QDONE
