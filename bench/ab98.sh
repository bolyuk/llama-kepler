R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8080
python3 $R/head_test.py $U prod | tail -1
python3 $R/imgtest.py 512 384 $U | cut -c1-120
python3 $R/imgtest.py 1600 1200 $U | cut -c1-120
python3 $R/longtest.py 98000 $U
python3 $R/imgtest.py 512 384 $U | cut -c1-120
python3 $R/vary.py $U
python3 $R/head_test.py $U prod | tail -1
nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader
systemctl show llama-server -p NRestarts -p ActiveState
echo QDONE
