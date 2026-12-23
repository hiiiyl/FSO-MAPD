"""Per-episode estimands use end-of-step queue after all service transitions."""
from .scenarios import W, LOOK
import numpy as np

def ratio(a,b):
    return a/b if b else None

def avg(x):
    x=[v for v in x if v is not None]
    return ratio(sum(x),len(x))

def delta(series):
    return series[-1]-series[0]

def window(steps,a,b):
    before=steps[a-1]['Q'] if a else steps[0]['requests']
    xs=steps[a:b]
    q=[x['Q'] for x in xs]
    arrived=sum(x['requests'] for x in xs if x['t'])
    done=sum(x['deliveries'] for x in xs)
    net=q[-1]-before
    assert net==arrived-done
    return dict(B=avg(q),throughput=done/len(q),growth=ratio(net,arrived),slope=net/len(q),
                arrived=arrived,real_rate=arrived/len(q),done=done,q_in=before,q_out=q[-1])

def summary(z,r):
    steps=z['steps']
    orders=z['orders']
    h=len(steps)
    a=h//4
    b=3*h//4
    out=window(steps,a,b)
    for k,left,right in [('warm',0,a),('first',a,h//2),('second',h//2,b),('last',b,h),('all',0,h)]:
        out.update({k+'_'+v:y for v,y in window(steps,left,right).items()})
    assert len(orders)==out['all_arrived']+steps[0]['requests']
    length=sorted(o['length'] for o in orders)
    if length:
        cutoff=length[(3*len(length)+3)//4-1]
        long=[o for o in orders if o['length']>=cutoff]
        observed=[o for o in orders if o['release']+W<=h]
        completed=[o for o in orders if o['delivered'] is not None]
        delay=[(o['delivered'] or h+1)-o['release'] for o in observed]
        out.update(cutoff=cutoff,long_n=len(long),long_rate=avg([int(o['delivered'] is not None) for o in long]),
               response_w=avg([min(W,x) for x in delay]),served_w=avg([int(x<=W) for x in delay]),eligible_w=len(delay),
               oldest=max((h-o['release'] for o in orders if not o['delivered']),default=0),
               oldest_main=max((b-o['release'] for o in orders if o['release']<b and (o['delivered'] or b+1)>b),default=0),
               unmet=1-len(completed)/len(orders),rate_external=(len(orders)-steps[0]['requests'])/h,
               distance=avg([o['dist'] for o in orders]),rebin=avg([int(x[7]!=x[8]) for x in r['requests']]),
               crossing=avg([x[9] for x in r['requests']]),
               passed=avg([int(o['passed']) for o in completed]) if r['crossing'] else None,
               n_orders=len(orders),n_delivered=len(completed),last_delivery=max((o['delivered'] for o in completed),default=0))
    dm=[x['decision'] for x in steps]
    time=[x['dispatch_ms']+x['move_ms'] for x in dm]
    out.update(fallbacks=sum(x['fallback'] for x in dm),stale=sum(x['stale'] for x in dm),
        checks=h*r['n']*(r['n']-1)//2,min_distance=min(x['min_distance'] for x in steps),violations=0,
        empty_steps=sum(x['empty_flight'] for x in steps),hover=sum(x['hover'] for x in steps),
        station_wait=sum(x['station_wait'] for x in steps),blocked=sum(x['blocked'] for x in steps),
        service_steps=sum(len(x['occupancy']) for x in steps),service_starts=len(z['service']),
        station_util=sum(len(x['occupancy']) for x in steps)/(h*len(r['sites'])),
        station_wait_started=avg([x[4]-x[3] for x in z['service']]),
        station_unfinished=sum('_' in o['end'] for o in orders),command=z['cmd'],seconds=z['time_s'],peak_mb=z['peak_mb'],
        decision_ms=avg(time),dispatch_ms=avg([x['dispatch_ms'] for x in dm]),move_ms=avg([x['move_ms'] for x in dm]))
    for q in [50,95,99,100]:out[f'p{q}_ms']=float(np.percentile(time,q))
    for flag in ('full','end','renewal','launch','startup','market','rent','long_range','proactive','conditional','search'):
        out[flag+'_n']=sum(bool(x.get(flag)) for x in dm[a:b])
    out['dispatch_n']=sum(bool(x['assigned']) for x in steps[a:b])
    if z['space']:
        s=z['space']
        for key,g in [('pre',s[:len(s)//2]),('post',s[len(s)//2:]),('whole',s)]:
            out.update({key+'_'+k:avg([x[k] for x in g]) for k in ['D','offline_D']})
            out.update({key+'_'+k:sum(bool(x[k]) for x in g) for k in ['no_demand','no_supply']})
            out[key+'_empty']=sum(sum(y[5] for y in x['zones']) for x in g)
            out[key+'_pickup_wait']=ratio(sum(sum(x['wait']) for x in g),sum(sum(y[6] for y in x['zones']) for x in g))
        offers=[x for x in dm if 'valid' in x]
        out.update(opportunities=len(offers),enabled=sum(x['valid']>0 for x in offers),
                   valid_bids=sum(x['valid'] for x in offers),dup=avg([x['dup'] for x in offers]),
                   changed=avg([int(x['changed']) for x in offers]),changed_n=sum(x['changed'] for x in offers))
    if z['motion']:
        out.update({'motion_'+k:sum(x[k] for x in z['motion']) for k in z['motion'][0] if k!='t'})
        out['motion_states']=len(z['motion'])
    return out
