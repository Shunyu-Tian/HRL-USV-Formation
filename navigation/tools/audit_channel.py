"""Check physical outside water separately from task-restricted reward fields."""
import json,sys
from pathlib import Path
import numpy as np
from shapely.geometry import LineString
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from prepare import geometry,distances,OUT
from environment import scenes,make_gates

def main():
    scene=scenes()['channel'];_,_,free,_=geometry(scene,restrict_channel=False)
    grid,xx,yy,distance=distances(scene,free)
    def cell(p):return tuple(np.round((np.asarray(p)[::-1]-grid[0])/.5).astype(int))
    outer=dict(scene,goal=[0,38]);_,_,_,outside=distances(outer,free)
    reachable=bool(np.isfinite(outside[cell(scene['start'])]) and np.isfinite(outside[cell(scene['goal'])]))
    _,_,restricted,_=geometry(scene);_,_,_,task=distances(scene,restricted)
    y,x=cell(scene['start']);path=[[float(grid[x]),float(grid[y])]]
    for _ in range(10000):
        candidates=[(task[ny,nx],ny,nx) for ny in range(max(0,y-1),min(len(grid),y+2)) for nx in range(max(0,x-1),min(len(grid),x+2))
            if (ny,nx)!=(y,x) and np.isfinite(task[ny,nx]) and (ny==y or nx==x or (np.isfinite(task[y,nx]) and np.isfinite(task[ny,x])))]
        value,ny,nx=min(candidates)
        if value>=task[y,x]-1e-9:break
        y,x=ny,nx;path.append([float(grid[x]),float(grid[y])])
    passed=0;gates=make_gates(scene)
    for p0,p1 in zip(np.asarray(path[:-1]),np.asarray(path[1:])):
        while passed<len(gates):
            g=gates[passed]
            if (p0-g['center'])@g['direction']<=1e-6 and (p1-g['center'])@g['direction']>=-1e-6 and LineString([p0,p1]).intersects(LineString([g['a'],g['b']])):passed+=1
            else:break
    data=dict(outside_water_sealed=False,outside_bypass_exists=reachable,
        path_via_outer_water_m=float(outside[cell(scene['start'])]+outside[cell(scene['goal'])]),
        shortest_physical_start_goal_m=float(distance[cell(scene['start'])]),
        task_field_path_passes_gates=passed,required_gates=9,task_field_route=path,
        training_maps=['main'],channel_used_for_training=False,map_geometry_modified=False,
        limitation='Outer water is open. A 40-feature policy trained only on the main map has no guarantee of nine ordered gates on this unseen map.')
    assert reachable and passed==9
    (OUT/'maps/channel_route_audit.json').write_text(json.dumps(data,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in data.items() if k!='task_field_route'}))
if __name__=='__main__':main()
