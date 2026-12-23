. /tmp/srv85.sh
XARGS="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"
srv F1 1 32768 "lp_deep" GGML_CUDA_DISABLE_FUSION=1; srv F0 1 32768 "lp_deep" GGML_CUDA_DISABLE_FUSION=1 KG_QSA_LISTS=0
echo "== F0 F1"; python3 $R/lp_cmp.py F0 F1
echo QDONE
