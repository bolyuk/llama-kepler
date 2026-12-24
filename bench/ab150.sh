# MTP head A1 (Colab pilot) against the stock head on the production model, build 0105
eval "$(sed -n '/^R=/p;/^srvm()/,/^}/p' /opt/llm/tmp/i8r/ab117.sh)"
MIX=Qwen4-35B-A3B-abliterated-Mix-33G.gguf; A1=tmp-Mix-A1.gguf; rm -f /opt/llm/tmp/kld/ref-down.bin
[ -f $Q/$A1 ] || LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib $R/mtp-graft $Q/$MIX /opt/llm/tmp/pilotA1/mtp-A1.gguf $Q/$A1 2>&1 | tail -3
df -h / | tail -1
srvm stock-1 $MIX 1
srvm A1-1 $A1 1
srvm A1-2-.85 $A1 2
srvm A1-2-.75 $A1 2 KG_MTP_ADAPT=0.75
srvm A1-2-always $A1 2 KG_MTP_ADAPT=0
export GT_THINK=1; srvm stock-1-think $MIX 1; srvm A1-1-think $A1 1; srvm A1-2-.85-think $A1 2; unset GT_THINK
srvm stock-1b $MIX 1
echo QDONE
