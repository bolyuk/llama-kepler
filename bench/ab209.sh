# decode indexer: keys loaded a group ahead
cd /opt/llm/tmp/ix; PATH=/opt/llm/cuda-11.8/bin:$PATH nvcc -O3 -use_fast_math -std=c++17 --extended-lambda -arch=sm_35 -w -Xptxas -v idxah.cu -o idxah 2>&1 | c++filt | grep -E "error|registers|spill" | sort | uniq -c
for d in 0 1; do for k in 24640 8192; do echo "-- keys $k"; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$d ./idxah 0 2 $k; done; done; echo QDONE
