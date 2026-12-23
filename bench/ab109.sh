cd /opt/llm/llama.cpp-master && PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-bench llama-server llama-cli llama-speculative-simple llama-perplexity -j 4 2>&1 | grep -E "error|Built target llama-server"
. /tmp/srv85.sh
D=/opt/llm/tmp/slots; mkdir -p $D; chmod 700 $D
XARGS="-ub 1024 --spec-draft-n-ubatch 128 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --no-reasoning-preserve --mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024 --slot-save-path $D"
for n in 12000 98000; do for m in save load; do
  printf 'import sys,subprocess\nsys.exit(subprocess.call(["python3","%s/slottest.py",sys.argv[1],"%s","%s"]))\n' $R $m $n > $R/st_$m.py
  srv st-$m-$n 1 102400 st_$m KG_Q8R_EXACT=0
done; done
ls -la $D; rm -f $D/slottest-*.bin; echo QDONE
