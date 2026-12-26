# How many columns pass the bound of k_top_k_sampled (top-k.cu), and how often a row falls back to the slow path: python3 topksim.py
import random,math
def rate(ncols,k,most,T=20000,CAP=2048):
    step=max(8,(ncols+most-1)//most); ns=ncols//step; ex=k//step
    sr=min(ns,ex+4*math.ceil(math.sqrt(ex))+4)
    lo=hi=0; tot=0
    for _ in range(T):
        # rank in the row of the sr-th best of the sample: sum of geometric gaps, stratified sample = one per step columns, order random
        r=0; p=1/step
        for _ in range(sr): r+=int(math.log(1-random.random())/math.log(1-p))+1
        tot+=r; lo+=r<k; hi+=r>CAP
    return step,sr,tot/T,lo/T,hi/T
random.seed(1)
for n,m in((25600,2048),(65536,2048),(102400,2048),(102400,4096),(131072,4096)): print(n,m,"step %d rank %d kept %.0f too few %.5f too many %.5f"%rate(n,512,m))
