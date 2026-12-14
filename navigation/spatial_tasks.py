"""Main-only spatially stratified start/goal tasks; never policy features."""
import json,math
from pathlib import Path
import numpy as np
from shapely.geometry import shape,Point
from geodesic import GeodesicField,RetargetableGeodesic
from route_sampling import RouteGeometry

class SpatialTasks:
    def __init__(self,folder):
        folder=Path(folder);data=json.loads((folder/'spatial_task_geometry.json').read_text(encoding='utf-8'))
        if data['scene']!='main':raise ValueError('Spatial learning is main-only')
        self.points=np.asarray(data['points'],float);self.spawn=shape(data['spawn'])
        self.cell_m=float(data['cell_m']);self.cells=np.floor(self.points/self.cell_m).astype(int)
        self.cell_keys,self.cell_id=np.unique(self.cells,axis=0,return_inverse=True)
        self.groups=[np.flatnonzero(self.cell_id==i) for i in range(len(self.cell_keys))]
        self.field=GeodesicField(folder/'distance_fields/main.npz');self.graph=RetargetableGeodesic(self.field)
        self.routes=RouteGeometry(folder/'route_geometry.json')
        self.node_ids=np.asarray(self.field.tree.query(self.points)[1],int)
    def jitter(self,p,rng):
        for _ in range(16):
            q=p+rng.uniform(-.24,.24,2)
            if self.spawn.covers(Point(q)):return q
        return p.copy()
    def sample(self,rng,distance_bin,level,*,detour_fraction=.6):
        lo,hi=distance_bin;wanted_detour=bool(rng.random()<detour_fraction)
        for _ in range(128):
            gcell=int(rng.integers(len(self.groups)));indices=self.groups[gcell]
            goal=self.jitter(self.points[int(rng.choice(indices))],rng)
            field=self.graph.for_goal(goal);distance=field.values[self.node_ids]
            candidates=np.flatnonzero((distance>=lo+.4)&(distance<hi-.4))
            if not len(candidates):continue
            detour=self.routes.detour_mask(goal,self.points[candidates])
            selected=candidates[detour==wanted_detour];fallback=not len(selected)
            if not len(selected):selected=candidates
            # Spatial cells are selected before points: small side passages
            # must not be drowned out by the area of large open basins.
            cell=int(rng.choice(np.unique(self.cell_id[selected])))
            selected=selected[self.cell_id[selected]==cell]
            start=self.jitter(self.points[int(rng.choice(selected))],rng)
            d,_=field.query(start)
            if not lo<=d<hi:continue
            bearing=math.degrees(math.atan2(goal[1]-start[1],goal[0]-start[0]))
            yaw=float(rng.uniform(-180,180)) if rng.random()<.3 else bearing+float(rng.uniform(-90,90))
            return dict(x=float(start[0]),y=float(start[1]),goal=goal.tolist(),yaw_deg=yaw,
                bearing_to_goal_deg=bearing,geodesic_m=d,prior_gates=0,official=False,stage=level,
                spatial_task=True,start_cell=self.cell_keys[cell].tolist(),goal_cell=self.cell_keys[gcell].tolist(),
                route_sampling_fallback=fallback,**self.routes.classify(start,goal))
        raise RuntimeError(f'No connected main-map spatial task in {distance_bin}; no native failure resampling')
