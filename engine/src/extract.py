from pathlib import Path
import json,gzip
def records(root):
 for r in map(json.loads,(root/'confirm.jsonl').read_bytes().splitlines()):
  w=json.load(gzip.open(root/'confirm'/f"{r['seed']}-{r['policy']}.json.gz"))
  assert all(w[k]==r[k] for k in ('charged','collision','policy','seed','completed','tape','checks'))
  assert len(w['commands'])==r['h'] and len(w['finishes'])==r['completed']
  q=[[0,0,0] for _ in range(4)]
  for i,v in enumerate(w['release_counts']):q[4*i//r['h']][0]+=v
  for t,a,p,_ in w['finishes']:
   group=q[4*a//r['h']]
   group[1]+=1
   group[2]+=p
  assert [sum(col) for col in zip(*q)]==[r['released'],r['completed'],r['weighted_service']]
  assert abs(w['mission_return']-sum((1+.1*(p-1))*(1-.5*(t-a)/r['h']) for t,a,p,_ in w['finishes']))<1e-8
  yield dict(seed=r['seed'],policy=r['policy'],quarters=q,reward=w['mission_return'],response=w['response_sum'])
def extract(root):
 with (root/'orders.jsonl').open('x',newline='\n') as out:
  for row in records(root):print(json.dumps(row,separators=(',',':')),file=out)
if __name__=='__main__': extract(Path.cwd())
