"""Training-only geometry labels; never enter the 36 policy inputs."""
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import shape,LineString

class RouteGeometry:
    def __init__(self,path):
        data=json.loads(Path(path).read_text(encoding='utf-8'))
        if data['scene']!='main':raise ValueError('Only main-map route geometry is trainable')
        self.water=shape(data['water']);self.land=shape(data['land'])
        self.families={k:shape(v) for k,v in data['families'].items()}
        # Stable codes are derived from the actual named geometry, never from
        # validation outcomes. Bitmasks also encode multi-obstacle routes.
        self.family_names=sorted(self.families)
    def classify(self,start,goal):
        line=LineString([start,goal]);blocked=self.land.intersects(line) or not self.water.covers(line)
        families=sorted(k for k,p in self.families.items() if p.intersects(line)) if blocked else []
        code=sum(1<<self.family_names.index(k) for k in families)
        if blocked and not code:code=1<<len(self.family_names)
        return dict(route_class='detour' if blocked else 'direct',
            route_family='+'.join(families) or ('shore_turn' if blocked else 'direct'),route_code=code)
    def detour_mask(self,start,goals):
        goals=np.asarray(goals,float)
        if not len(goals):return np.empty(0,dtype=bool)
        lines=shapely.linestrings(np.stack([np.broadcast_to(start,goals.shape),goals],axis=1))
        return shapely.intersects(self.land,lines)|~shapely.covers(self.water,lines)
