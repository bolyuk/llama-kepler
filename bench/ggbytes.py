import sys, os, collections, re
sys.path.insert(0, '/opt/llm/kepler-bench')
from ggufmini import parse
p=sys.argv[1]; g=parse(p); size=os.path.getsize(p)
kv={k:v for k,t,v,a,b in g['kvs']}
for k in kv:
    if any(s in k for s in ('expert','block_count','embedding_length','nextn','context_length','head_count','vocab','full_attention','interval','hc','feed_forward')) and not k.startswith('tokenizer'):
        print(k, kv[k] if not isinstance(kv[k],tuple) else kv[k][:3])
T=sorted(g['tens'], key=lambda t:t[3])
for i,t in enumerate(T):
    nxt = T[i+1][3] if i+1<len(T) else size-g['data0']
    t.append(nxt-t[3])
arch=[k for k in kv if k.endswith('.expert_used_count')][0]
k_used=kv[arch]; n_exp=kv[arch.replace('expert_used_count','expert_count')]
nl=kv[arch.replace('expert_used_count','block_count')]
nn=kv.get(arch.replace('expert_used_count','nextn_predict_layers'),0)
print('k_used',k_used,'n_exp',n_exp,'blocks',nl,'nextn',nn)
cat=collections.defaultdict(float); typ=collections.defaultdict(float)
tn={0:'f32',1:'f16',8:'q8_0',12:'q4_K',13:'q5_K',14:'q6_K',23:'iq4_xs',30:'bf16'}
for n,d,ty,off,sz in T:
    m=re.match(r'blk\.(\d+)\.(.*)\.weight',n)
    if m:
        b=int(m.group(1)); base=m.group(2)
        if b>=nl-nn: cat['MTP block (draft)']+=sz; continue
        if base.endswith('_exps'):
            act=sz*k_used/n_exp; c='experts '+base.split('_')[1]+' ('+tn.get(ty,str(ty))+')'
        else:
            act=sz; c=re.sub(r'\d+','',base.split('.')[0]) if not base.startswith('ffn') else base
            if c.startswith('attn') or c.startswith('ssm') or c.startswith('indexer'): c=c.split('_')[0]+'* '
            c=c+' ('+tn.get(ty,str(ty))+')'
        cat[c]+=act; typ[tn.get(ty,str(ty))]+=act
    else:
        if 'per_layer' in n: cat['CPU '+n]+=0; continue
        if n=='token_embd.weight': continue
        cat[n+' ('+tn.get(ty,str(ty))+')']+=sz; typ[tn.get(ty,str(ty))]+=sz
tot=sum(cat.values())-cat['MTP block (draft)']
for c,v in sorted(cat.items(), key=lambda x:-x[1]): print('%-50s %8.1f MB/token' % (c, v/1e6))
print('TOTAL target bytes/token %.1f MB' % (tot/1e6))
for c,v in sorted(typ.items(), key=lambda x:-x[1]): print('  type %-8s %8.1f MB' % (c, v/1e6))
