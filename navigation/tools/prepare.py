"""Build geometric start pools, frozen acceptance cases and an untrained TD3.

No environment, optimizer update, old model or old replay is executed/read.
"""
import hashlib,heapq,json,math,sys
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import Point,LineString,box
from shapely.ops import unary_union
from shapely.affinity import scale
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from geometry import waterline
from paths import OUT

def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def geometry(scene,restrict_channel=True):
    data=json.loads((OUT/'maps'/(scene['id']+'_geometry.json')).read_text(encoding='utf-8'))
    obstacles=[];boundary=box(-42,-42,42,42);flip=lambda p:scale(p,xfact=1,yfact=-1,origin=(0,0))
    for actor in data['actors']:
        name=actor['name']
        if name=='CompactMountain':
            # This open-bottom mountain mesh intersects z=0 in the inner lake
            # shoreline. The enclosed polygon is navigable WATER, not land.
            boundary=flip(waterline(data,actor));continue
        if name in ('CompactBed','BenchmarkStart_Marker','BenchmarkGoal_Marker') or 'NO_COLLISION' in actor['collision']:continue
        if not (name.startswith(('Gate','Island','Rock_','B0','MovingObstacle_','Shore'))):continue
        polys=[p for z in (-.15,0.,.15) if (p:=waterline(data,actor,z)) is not None]
        if polys:obstacles.append(flip(unary_union(polys)))
    obstacle=unary_union(obstacles)
    if scene['id']=='channel' and restrict_channel:
        # Starts and Dijkstra stay in the intended channel; gate checks also
        # constrain the executed trajectory, so an outside bypass cannot pass.
        route=LineString([[-34,0],*scene['channel_centerline'],[34,0]])
        boundary=boundary.intersection(route.buffer(scene['channel_width_m']/2,cap_style='square'))
    free=boundary.buffer(-.7).difference(obstacle.buffer(.7))
    spawn=boundary.buffer(-1.5).difference(obstacle.buffer(1.5))
    return boundary,obstacle,free,spawn

def distances(scene,free):
    grid=np.arange(-44.,44.001,.5);xx,yy=np.meshgrid(grid,grid)
    mask=shapely.contains_xy(free,xx,yy);goal=np.asarray(scene['goal'])
    iy,ix=np.unravel_index(np.argmin(np.where(mask,(xx-goal[0])**2+(yy-goal[1])**2,np.inf)),mask.shape)
    dist=np.full(mask.shape,np.inf);dist[iy,ix]=float(np.hypot(xx[iy,ix]-goal[0],yy[iy,ix]-goal[1]));queue=[(dist[iy,ix],iy,ix)]
    while queue:
        value,y,x=heapq.heappop(queue)
        if value>dist[y,x]+1e-9:continue
        for dy,dx in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
            ny,nx=y+dy,x+dx
            if not(0<=ny<len(grid) and 0<=nx<len(grid)) or not mask[ny,nx]:continue
            if dy and dx and not(mask[y,nx] and mask[ny,x]):continue
            proposed=value+math.hypot(dx,dy)*.5
            if proposed<dist[ny,nx]:dist[ny,nx]=proposed;heapq.heappush(queue,(proposed,ny,nx))
    return grid,xx,yy,dist

def prepare():
    cfg=json.loads((ROOT/'configs/training.json').read_text(encoding='utf-8'))
    manifest=json.loads((ROOT/'configs/maps.json').read_text(encoding='utf-8'))
    rng=np.random.default_rng(cfg['seed']);summary={};pools={};suites={k:{} for k in ['development','confirmation','heldout']}
    for scene in [manifest['main'],*manifest['benchmarks']]:
        boundary,obstacles,free,spawn=geometry(scene);grid,xx,yy,distance=distances(scene,free)
        fields=OUT/'prepared/distance_fields';fields.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(fields/(scene['id']+'.npz'),grid=grid,distance=distance,goal=np.asarray(scene['goal']),
            scene=scene['id'],resolution_m=.5,reward_only=False,channel_task_constrained=scene['id']=='channel')
        valid=shapely.contains_xy(spawn,xx,yy)&np.isfinite(distance)&(distance>=2.5)
        entries=[]
        for y,x in np.argwhere(valid):
            prior=0
            if scene['id']=='channel':
                route=LineString(scene['channel_centerline']);s=route.project(Point(xx[y,x],yy[y,x]))
                prior=int(np.searchsorted(np.linspace(0,route.length,9),s,side='left'))
            entries.append(dict(x=float(xx[y,x]),y=float(yy[y,x]),geodesic_m=float(distance[y,x]),prior_gates=prior))
        pools[scene['id']]=entries
        bins=cfg['curriculum']['geodesic_bins_m'];counts=[sum(a<=e['geodesic_m']<b for e in entries) for a,b in bins]
        if scene['id']=='main' and any(n<8 for n in counts):raise RuntimeError('Insufficient main starts per curriculum bin: '+str(counts))
        start=np.asarray(scene['start']);goal=np.asarray(scene['goal']);positions=set()
        for partition in suites:
            cases=[]
            for i in range(100):
                # The official saved start is present in every partition, with
                # disjoint headings/phase; the other cases jitter by <=0.75 m.
                for _ in range(10000):
                    p=start if i==0 else start+rng.uniform(-.75,.75,2)
                    yaw=scene['start_yaw_deg']+float(rng.uniform(-90,90));phase=float(rng.uniform(0,4))
                    identity=tuple(np.round([*p,yaw,phase],6))
                    if spawn.contains(Point(p)) and identity not in positions:break
                else:raise RuntimeError('Cannot register safe official starts: '+scene['id'])
                ix=int(np.clip(np.round((p[0]-grid[0])/.5),0,len(grid)-1));iy=int(np.clip(np.round((p[1]-grid[0])/.5),0,len(grid)-1))
                if not np.isfinite(distance[iy,ix]):raise RuntimeError('Official start not connected to goal')
                positions.add(identity);cases.append(dict(id=f'{scene["id"]}_{partition}_{i:03d}',x=float(p[0]),y=float(p[1]),
                    yaw_deg=yaw,phase_s=phase,prior_gates=0,official=True,geodesic_m=float(distance[iy,ix])))
            suites[partition][scene['id']]=cases
        summary[scene['id']]=dict(starts=len(entries),bin_counts=counts,max_geodesic_m=max(e['geodesic_m'] for e in entries),
            fixed_start_geodesic_m=suites['development'][scene['id']][0]['geodesic_m'])
    # Register the EP300 sampler against the present 8 m / 7 m map geometry.
    main=manifest['main'];_,_,_,spawn=geometry(main)
    table_rng=np.random.default_rng(cfg['seed']+702);levels=[]
    for lo,hi in cfg['curriculum']['geodesic_bins_m'][:7]:
        eligible=[e for e in pools['main'] if lo<=e['geodesic_m']<hi]
        if len(eligible)<60:raise ValueError('Cannot register 60 distinct starts per distance bin')
        chosen=[]
        for i in table_rng.choice(len(eligible),60,replace=False):
            point=dict(eligible[int(i)])
            point['bearing_to_goal_deg']=math.degrees(math.atan2(main['goal'][1]-point['y'],main['goal'][0]-point['x']))
            chosen.append(point)
        levels.append(chosen)
    official=dict(x=main['start'][0],y=main['start'][1],yaw_deg=main['start_yaw_deg'],
        geodesic_m=summary['main']['fixed_start_geodesic_m'],prior_gates=0)
    jitter=[]
    for _ in range(10000):
        radius=math.sqrt(float(table_rng.random()));angle=table_rng.uniform(0,2*math.pi)
        p=np.asarray(main['start'])+radius*np.array([math.cos(angle),math.sin(angle)])
        if spawn.contains(Point(p)):jitter.append(dict(x=float(p[0]),y=float(p[1])))
        if len(jitter)==1000:break
    if len(jitter)!=1000:raise RuntimeError('Insufficient safe registered official jitter')
    pools['ep300_start_table']=dict(levels=levels,official=official,official_jitter=jitter)
    write(OUT/'prepared/start_pools.json',pools)
    for partition,values in suites.items():
        path=OUT/'prepared'/(partition+'_cases.json')
        if not path.exists():write(path,values)
    import torch
    from agent import TD3
    from observation import SIZE,SCHEMA
    torch.set_num_threads(cfg['cpu_threads']);torch.manual_seed(cfg['seed']);agent=TD3(cfg)
    initial=OUT/'prepared/initial.pt'
    if not initial.exists():torch.save(agent.state_dict(),initial)
    else:
        saved=torch.load(initial,weights_only=True)
        if saved['updates']!=0 or saved['schema']!=SCHEMA:raise RuntimeError('Existing initial model differs')
    from lake.pd import PDGains
    from dataclasses import asdict
    write(OUT/'prepared/summary.json',dict(schema=SCHEMA,observation_size=SIZE,updates=0,scratch=True,
        source_weights_imported=False,replay_imported=False,initial_sha256=sha(initial),scenes=summary,pd=asdict(PDGains()),
        training_started=False,map_approval='geometry_previously_accepted_training_paused',
        distance_fields='0.5 m, curriculum and diagnostics only; reward and HER use Euclidean distance',
        training_maps=['main'],validation_maps=[s['id'] for s in manifest['benchmarks']],
        case_contract='300 registered cases per map; identical frozen policy across maps; no success filtering'))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':prepare()
