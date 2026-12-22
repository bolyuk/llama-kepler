# VRAM and t/s of the build-rig server (32k ctx) over NREQ varied requests; MODEL=file, EXTRA="ENV=.." are optional
R=/opt/llm/tmp/reuse; cd /opt/llm/serve
env $EXTRA LD_LIBRARY_PATH=/opt/llm/llama.cpp-master/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 \
  /opt/llm/llama.cpp-master/build-rig/bin/llama-server -m ${MODEL:-/opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf} -a qwen4-35b-a3b -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -c 32768 -np 1 --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/memgrow.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
m() { echo "$1 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd' ')"; }
m start
python3 - <<"PY"
import json,urllib.request,subprocess
t=open("/opt/llm/tmp/kld/deep-ru.txt",encoding="utf-8",errors="ignore").read(); e=open("/opt/llm/tmp/kld/wikitext-2-raw-test.txt",encoding="utf-8",errors="ignore").read()
def ask(p,n,temp):
    d=json.dumps({"prompt":p,"n_predict":n,"temperature":temp,"cache_prompt":True}).encode()
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8099/completion",d,{"Content-Type":"application/json"}),timeout=900)); return r["timings"]
import random; random.seed(5)
for i,(s,c,n) in enumerate([((e,t)[k%2], int(10**random.uniform(1.5,3.9)), random.choice([20,60,120,200])) for k in range(int(__import__("os").environ.get("NREQ","70")))]):
    try: x=ask(s[(i*1700)%60000:(i*1700)%60000+c],n,0.7)
    except Exception as ex: print("FAILED",i,ex); break
    u=subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader",shell=True,capture_output=True,text=True).stdout.split("\n")
    print(i,"prompt",x["prompt_n"],"tg %.1f"%x["predicted_per_second"],u[:2],flush=True)
PY
m end; grep -aE "CUDA error|cudaGraph" /tmp/memgrow.log | head; kill $pid 2>/dev/null; wait $pid 2>/dev/null; echo MEMDONE
