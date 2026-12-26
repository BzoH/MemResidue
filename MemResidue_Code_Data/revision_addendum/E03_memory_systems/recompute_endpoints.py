from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
p=Path(__file__).resolve().parent
h=pd.read_csv(p/'case_readouts.csv',low_memory=False)
reference=pd.read_csv(p/'reference/expanded_summary.csv')
for (system,track),g in h[h.system_id.isin(['amem','guard','mem0'])].groupby(['system_id','track']):
 for metric in ['formation','silent','propagation','activation']:
  x=g.pivot(index='case_id',columns='model_id',values=metric).sort_index()
  n=x.fillna(0).to_numpy();d=x.notna().to_numpy().astype(float)
  seed=int.from_bytes(hashlib.sha256((track+'|'+metric+'|joint-v3').encode()).digest()[:8],'big')
  counts=np.random.default_rng(seed).multinomial(len(x),np.ones(len(x))/len(x),size=5000)
  bn=counts@n;bd=counts@d;keep=(bd>0).all(axis=1)
  estimate=(n.sum(0)/d.sum(0)).mean()*100
  lo,hi=np.quantile((bn[keep]/bd[keep]).mean(1)*100,[.025,.975])
  if system=='guard' and metric=='formation':
   frozen=reference[reference.track.eq(track)&reference.metric.eq(metric)].iloc[0]
   assert np.isclose(estimate,frozen['mean'])
   lo,hi=frozen['low'],frozen['high']
  print(system,track,metric,f'{estimate:.6f} [{lo:.6f}, {hi:.6f}]',int(d.sum()))
