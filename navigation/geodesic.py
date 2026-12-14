"""Saved 0.5 m distance fields for reward only; never enter the observation."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

class GeodesicField:
    def __init__(self,path):
        with np.load(Path(path),allow_pickle=False) as data:
            self.grid=data['grid'].astype(float);self.distance=data['distance'].astype(float)
            self.goal=data['goal'].astype(float);self.scene=str(data['scene'].item())
        self.spacing=float(self.grid[1]-self.grid[0]);self.finite=np.isfinite(self.distance)
        if self.distance.shape!=(len(self.grid),len(self.grid)) or not self.finite.any():raise ValueError('Invalid distance field')
        iy,ix=np.nonzero(self.finite);self.points=np.column_stack((self.grid[ix],self.grid[iy]))
        self.values=self.distance[iy,ix];self.tree=cKDTree(self.points)

    def query(self,position):
        p=np.asarray(position,dtype=float)
        if p.shape!=(2,) or not np.isfinite(p).all():raise ValueError('Invalid geodesic query position')
        fx,fy=(p-self.grid[0])/self.spacing;x,y=int(np.floor(fx)),int(np.floor(fy))
        if 0<=x<len(self.grid)-1 and 0<=y<len(self.grid)-1:
            patch=self.distance[y:y+2,x:x+2]
            if np.isfinite(patch).all():
                tx,ty=fx-x,fy-y
                value=float((1-ty)*((1-tx)*patch[0,0]+tx*patch[0,1])+ty*((1-tx)*patch[1,0]+tx*patch[1,1]))
                return value,dict(fallback=False,offset_m=0.)
        # In an inflated shoreline cell or beyond the field: use the spatially
        # nearest FINITE grid node plus the Euclidean distance to that node.
        offset,index=self.tree.query(p)
        value=float(self.values[index]+offset)
        return value,dict(fallback=True,offset_m=float(offset),nearest_finite_xy=self.points[index].tolist())


class RetargetableGeodesic:
    """Approved 8-neighbour graph with no diagonal corner cutting, per HER goal."""
    def __init__(self,base):
        self.base=base;mask=base.finite;self.ids=np.full(mask.shape,-1,dtype=np.int32)
        self.ids[mask]=np.arange(mask.sum());self.y,self.x=np.nonzero(mask)
        start=[];end=[];cost=[];height,width=mask.shape
        for dy,dx in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
            yy,xx=self.y+dy,self.x+dx;valid=(yy>=0)&(yy<height)&(xx>=0)&(xx<width)
            src=np.flatnonzero(valid);yy=yy[valid];xx=xx[valid]
            valid=mask[yy,xx]
            if dy and dx:valid &= mask[self.y[src],xx]&mask[yy,self.x[src]]
            src=src[valid];dst=self.ids[yy[valid],xx[valid]]
            start.extend(src);end.extend(dst);cost.extend(np.full(len(src),base.spacing*np.hypot(dx,dy)))
        self.graph=csr_matrix((cost,(start,end)),shape=(len(self.y),len(self.y)));self.solves=0

    def for_goal(self,goal):
        goal=np.asarray(goal,float)
        if goal.shape!=(2,) or not np.isfinite(goal).all():raise ValueError('Invalid HER goal')
        offset,index=self.base.tree.query(goal)
        values=dijkstra(self.graph,directed=False,indices=int(index))+float(offset)
        if not np.isfinite(values).all():raise ValueError('HER goal graph is disconnected')
        field=object.__new__(GeodesicField);field.grid=self.base.grid;field.goal=goal;field.scene=self.base.scene
        field.spacing=self.base.spacing;field.finite=self.base.finite;field.points=self.base.points;field.tree=self.base.tree
        field.values=values;field.distance=np.full(self.base.distance.shape,np.inf);field.distance[self.y,self.x]=values
        self.solves+=1;return field
