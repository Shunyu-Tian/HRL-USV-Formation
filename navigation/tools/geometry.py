"""Saved mesh waterline polygons; geometric facts never enter policy/reward."""
import math
import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union,polygonize


def waterline(data,actor,z=0.):
    mesh=data['meshes'][actor['mesh']]
    vertices=np.asarray(mesh['vertices_local_m'],float)*actor['scale']
    angle=math.radians(actor['yaw_deg']);c,s=math.cos(angle),math.sin(angle)
    rotation=np.array([[c,-s],[s,c]])
    vertices[:,:2]=vertices[:,:2]@rotation.T+actor['location'][:2]
    vertices[:,2]+=actor['location'][2]
    tris=vertices[np.asarray(mesh['triangles'],int).reshape(-1,3)]
    tris=tris[(tris[:,:,2].min(1)<=z)&(tris[:,:,2].max(1)>=z)]
    segments=[]
    for tri in tris:
        points=[]
        for a,b in zip(tri,np.roll(tri,-1,axis=0)):
            if abs(a[2]-z)<1e-6:points.append(a[:2])
            elif (a[2]-z)*(b[2]-z)<0:points.append(a[:2]+(b[:2]-a[:2])*(z-a[2])/(b[2]-a[2]))
        points=np.unique(np.round(points,5),axis=0)
        if len(points)>=2:segments.append(LineString(points[:2]))
    polygons=list(polygonize(unary_union(segments)))
    return max(polygons,key=lambda p:p.area) if polygons else None
