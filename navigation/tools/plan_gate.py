"""Solve the actual minimum shore gap; old fixed-section widths are obsolete."""
import json
import math
from pathlib import Path
from shapely.affinity import translate
from shapely.ops import nearest_points
from geometry import waterline

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(json.loads((ROOT/'configs/training.json').read_text(encoding='utf-8'))['output_root'])/'maps'
data=json.loads((OUT/'original_geometry.json').read_text(encoding='utf-8'))
q=math.sqrt(.5);records={}
for gate in ('Gate01','Gate02'):
    actors=[next(a for a in data['actors'] if a['name']==gate+'_'+side) for side in ('West','East')]
    polygons=[(z,waterline(data,actors[0],z),waterline(data,actors[1],z)) for z in (-.15,0.,.15)]
    def measure(shift):
        result=[]
        for z,a,b in polygons:
            a=translate(a,xoff=-q*shift,yoff=q*shift);b=translate(b,xoff=q*shift,yoff=-q*shift)
            p1,p2=nearest_points(a,b)
            result.append({'z_m':z,'width_m':a.distance(b),'a_ue_m':list(p1.coords)[0],'b_ue_m':list(p2.coords)[0]})
        return min(result,key=lambda r:r['width_m']),result
    original,original_planes=measure(0.)
    target=8.0 if gate=='Gate01' else 7.0
    low,high=-8.,8.
    for _ in range(50):
        mid=(low+high)/2;width=measure(mid)[0]['width_m']
        if width>target:low=mid
        else:high=mid
    shift=(low+high)/2
    after,after_planes=measure(shift)
    moves=[]
    for sign,actor in zip((-1,1),actors):
        old=actor['location'];new=[old[0]+sign*q*shift,old[1]-sign*q*shift,old[2]]
        moves.append({'actor':actor['name'],'from_ue_m':old,'to_ue_m':new})
    records[gate]={'original_minimum':original,'original_planes':original_planes,
        'proposed_minimum':after,'proposed_planes':after_planes,'moves':moves,'shift_per_side_m':shift}
plan={'method':'minimum polygon-to-polygon shore gap at z=-.15,0,.15 m; native ray verification follows',
      'Gate01':records['Gate01'],'Gate02':records['Gate02'],
      'documentation_2p5_1p8_matches_saved_map':False,'user_targets_m':{'Gate01':8.0,'Gate02':7.0},
      'note':'User superseded the earlier 3.2 m draft: front=8 m, rear=7 m. Original assets remain unchanged.'}
(ROOT/'configs/gate_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'gate_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({g:{'old':records[g]['original_minimum']['width_m'],'proposed':records[g]['proposed_minimum']['width_m']} for g in records}))
