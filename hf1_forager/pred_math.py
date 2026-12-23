B0_bytes = 5.211; BW = 55.0; B0 = BW / B0_bytes
print("B0", round(B0, 2))
def tps(b): return BW / b
# 2:4 on 4-bit values: kept half -> 2.0 bpw + metadata ~0.5 bpw => ~2.5 bpw on linears; indices
h=4096; inter=12288; L=36; V=151936; kv=8*128
emb=V*h; layers=L*(h*h + 2*h*kv + h*h + 3*h*inter); kvb=L*2*kv*2*4096/1e9
def lin(bpw, frac=1.0): return (layers*frac*bpw/8 + 2*emb*4.5/8)/1e9 + kvb
for name, b in [("2:4 2.5bpw", lin(2.5)), ("3bit", lin(3.0)), ("2bit QTIP", lin(2.25)), ("ternary 1.75", lin(1.75))]:
    print(name, round(b,3), round(tps(b),1), "delta", round(tps(b)-B0,1))
# activation sparsity: FFN share
ffn = L*3*h*inter; print("ffn share of layers", round(ffn/layers,3), "ffn share of bytes", round(ffn*4.5/8/1e9/B0_bytes,3))
for s in [0.3, 0.4]:
    b = B0_bytes - s*ffn*4.5/8/1e9
    print("act sparsity", s, round(b,3), round(tps(b),1), "delta", round(tps(b)-B0,1))
# low rank: suppose 25% of FFN weights replaced by factors with 0.6x bytes
for save in [0.10, 0.15]:
    b = B0_bytes*(1-save); print("lowrank save", save, round(tps(b),1), round(tps(b)-B0,1))
# spec decode dense
for alpha, K, d in [(0.6,4,0.05),(0.7,4,0.05),(0.75,4,0.08)]:
    tau=(1-alpha**K)/(1-alpha); net=tau/(1+d*(K-1)); print("spec", alpha, K, "tau", round(tau,2), "net", round(net,2), "tps", round(B0*net,1), "delta", round(B0*net-B0,1))
# ngram
for alpha, K in [(0.3,3),(0.5,3)]:
    tau=(1-alpha**K)/(1-alpha); net=tau/1.02; print("ngram", alpha, "net", round(net,2), "delta", round(B0*net-B0,1))
# prompt-lookup prose low acceptance
alpha=0.2; K=4; tau=(1-alpha**K)/(1-alpha); print("pld prose", round(tau,2), round(B0*tau/1.02-B0,1))
# MoE swaps at 4-bit eff 4.5 bpw
for name, act, kvgb in [("Ling-mini-2.0",1.4,0.047),("LFM2.5-8B-A1B",1.5,0.014),("Granite-4.0-H-Tiny",1.0,0.012),("ZAYA1-8B",0.76,0.05)]:
    b = act*4.5/8 + kvgb + 0.04
    print(name, "bytes", round(b,3), "tps", round(tps(b),1), "delta", round(tps(b)-B0,1))
# MoE-Spec on Ling 4-bit: 1.35x
b = 1.4*4.5/8 + 0.047 + 0.04; print("Ling+MoE-Spec 1.35x", round(tps(b)*1.35,1), "incremental", round(tps(b)*0.35,1))
# KV
for kb, lab in [(1.0625,"Q8"),(0.5625,"Q4")]:
    b = B0_bytes - kvb + L*2*kv*kb*4096/1e9; print("KV", lab, round(b,3), round(tps(b),1), round(tps(b)-B0,1))
# SnapKV keep 1024 of 4096 -> KV/4
b = B0_bytes - kvb*0.75; print("snapkv 1024", round(tps(b),1), round(tps(b)-B0,1))
# sketch attention keep 25% KV
b = B0_bytes - kvb*0.75; print("sketch 25%", round(tps(b),1), round(tps(b)-B0,1))
# fusion: assume <=3% step time non-weight traffic/launch
print("fusion 3%", round(B0/0.97-B0,2))
# tensor network 30% param cut but contraction overhead
b = B0_bytes*0.85; print("TN", round(tps(b),1), round(tps(b)-B0,1))
