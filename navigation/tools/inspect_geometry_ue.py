"""Read collision-relevant saved geometry and transforms; do not edit assets."""
from pathlib import Path
import json
import traceback
import unreal as u

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(json.loads((ROOT/'configs/training.json').read_text(encoding='utf-8'))['output_root'])/'maps'
spec=json.loads((ROOT/'configs/maps.json').read_text(encoding='utf-8'))


def inspect(map_path,save_geometry=True):
    u.EditorLevelLibrary.load_level(map_path);u.FormationWater.finish_asset_compilation()
    records=[];meshes={}
    for actor in u.EditorLevelLibrary.get_all_level_actors():
        if not isinstance(actor,u.StaticMeshActor) or isinstance(actor,u.FormationWater):continue
        component=actor.static_mesh_component;mesh=component.static_mesh
        if not mesh:continue
        label=actor.get_actor_label();path=mesh.get_path_name()
        position=component.get_world_location();rotation=component.get_world_rotation();scale=component.get_world_scale()
        origin,extent=actor.get_actor_bounds(False)
        row={'name':label,'mesh':path,'location':[position.x/100,position.y/100,position.z/100],
            'yaw_deg':rotation.yaw,'rotation_deg':[rotation.roll,rotation.pitch,rotation.yaw],
            'scale':[scale.x,scale.y,scale.z],
            'bounds_center':[origin.x/100,origin.y/100,origin.z/100],
            'bounds_extent':[extent.x/100,extent.y/100,extent.z/100],
            'collision':str(component.get_collision_enabled()),'tags':[str(t) for t in actor.tags]}
        records.append(row)
        if save_geometry and path not in meshes:
            vertices=[];triangles=[]
            for section in range(mesh.get_num_sections(0)):
                data=u.ProceduralMeshLibrary.get_section_from_static_mesh(mesh,0,section)
                offset=len(vertices);vertices += [[p.x/100,p.y/100,p.z/100] for p in data[0]]
                triangles += [int(i)+offset for i in data[1]]
            meshes[path]={'vertices_local_m':vertices,'triangles':triangles}
    return {'map':map_path,'actors':records,'meshes':meshes}


try:
    OUT.mkdir(parents=True,exist_ok=True)
    original=inspect('/Game/FormationHarbor/Maps/FormationLake_Compact')
    (OUT/'original_geometry.json').write_text(json.dumps(original),encoding='utf-8')
    for scene in [spec['main'],*spec['benchmarks']]:
        data=inspect(scene['map'])
        (OUT/(scene['id']+'_geometry.json')).write_text(json.dumps(data),encoding='utf-8')
    print('STATIC_V20_GEOMETRY_EXPORTED')
except Exception:
    (OUT/'geometry_export_error.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
