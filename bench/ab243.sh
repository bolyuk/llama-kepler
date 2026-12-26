# Two drafts per round again (A34): heads A1 (Colab pilot) and v3 against the stock head, build 0136
eval "$(sed -n '/^R=/p;/^srvm()/,/^}/p' /opt/llm/tmp/i8r/ab117.sh)"
export LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib
MIX=Qwen4-35B-A3B-abliterated-Mix-33G.gguf; T=tmp-Mix-head.gguf
git log --oneline | head -1; git status --short -uno
graft() { rm -f $Q/$T; $R/mtp-graft $Q/$MIX $1 $Q/$T 2>&1 | tail -1; ls -l $Q/$T | awk '{print $5}'; }
srvm stock-1 $MIX 1
for h in A1 v3; do
  [ $h = A1 ] && graft /opt/llm/tmp/pilotA1/mtp-A1.gguf || graft $Q/mtp-Qwen4-35B-A3B-chaintuned-v3-Q8_0.gguf
  srvm $h-1 $T 1
  srvm $h-2-always $T 2 KG_MTP_ADAPT=0
  srvm $h-2-.75 $T 2 KG_MTP_ADAPT=0.75
  srvm $h-2-.85 $T 2 KG_MTP_ADAPT=0.85
  GT_THINK=1 srvm $h-2-.85-think $T 2 KG_MTP_ADAPT=0.85
done
rm -f $Q/$T
GT_THINK=1 srvm stock-1-think $MIX 1
srvm stock-1b $MIX 1
echo QDONE
