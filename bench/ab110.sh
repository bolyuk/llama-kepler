cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH
cmake -B build-rig -DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_F16C=ON -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_BMI2=OFF > /tmp/cmake110.log 2>&1 || tail -5 /tmp/cmake110.log
cmake --build build-rig --target llama-bench llama-server llama-cli llama-speculative-simple llama-perplexity -j 4 2>&1 | grep -E " error|Error |Built target llama-server$"
git status --short | head -3; git log --oneline | head -1
CUDA=/opt/llm/cuda-11.8 python3 /opt/llm/tmp/reuse/spillgate.py build-rig/bin/libggml-cuda.so /tmp/spill-baseline.txt --write
CUDA=/opt/llm/cuda-11.8 python3 /opt/llm/tmp/reuse/spillgate.py build-rig/bin/libggml-cuda.so /tmp/spill-baseline.txt
. /tmp/srv85.sh
XARGS="-ub 1024 --spec-draft-n-ubatch 128 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"
srv avx 1 102400 "head_test head_test" KG_Q8R_EXACT=0
echo QDONE
