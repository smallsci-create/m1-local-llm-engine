h=4096; inter=12288; L=36; V=151936; kv=8*128
emb = V*h
attn = h*h + h*kv + h*kv + h*h
mlp = 3*h*inter
layers = L*(attn+mlp)
tot = layers + 2*emb
print('emb', emb/1e9, 'layers', layers/1e9, 'total', tot/1e9)
kvb = L*2*kv*2*4096/1e9
for bpw in [4.5, 4.25]:
  w = tot*bpw/8/1e9
  b = w+kvb
  print(bpw, 'weights GB', round(w,3), 'kv4k GB', round(kvb,3), 'bytes/tok', round(b,3), [(bw, round(bw/b,1)) for bw in (50,55,68.25)])
w = tot*4.5/8/1e9
b = w+kvb
for bpw in [3.0, 2.5, 2.0, 1.75]:
  nb = (layers*bpw/8 + 2*emb*4.5/8)/1e9 + kvb
  print('linear', bpw, 'bytes', round(nb,3), 'tps55', round(55/nb,1), 'delta', round(55/nb-55/b,1), 'ratio', round(b/nb,3))
for kb in [1.0625, 0.5625]:
  nb = w + L*2*kv*kb*4096/1e9
  print('kv bytes/elem', kb, 'bytes', round(nb,3), 'tps55', round(55/nb,1), 'delta', round(55/nb-55/b,1))
