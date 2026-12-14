"""Create separate V20 acceptance maps; never overwrite historical maps/meshes."""
from pathlib import Path
import json
import math
import traceback
import unreal as u

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(json.loads((ROOT/'configs/training.json').read_text(encoding='utf-8'))['output_root'])/'maps'
BASE='/Game/FormationHarbor/StaticV20/Maps'
E=u.EditorAssetLibrary
L=u.EditorLevelLibrary


def trace(world,a,b,ignore):
    return u.SystemLibrary.line_trace_single(world,u.Vector(*a),u.Vector(*b),
        u.TraceTypeQuery.TRACE_TYPE_QUERY1,True,ignore,u.DrawDebugTrace.NONE)


def gate_width(world,actors,name):
    center=(-13.,-13.) if name=='Gate01' else (13.,13.)
    q=math.sqrt(.5);ignore=[a for a in actors if a.get_actor_label() not in (name+'_West',name+'_East')]
    rows=[]
    for z in (-.15,0.,.15):
        for j in range(-24,25):
            s=j*.25;x=(center[0]+s*q)*100;y=(center[1]+s*q)*100
            a=trace(world,(x,y,z*100),(x-2500*q,y+2500*q,z*100),ignore)
            b=trace(world,(x,y,z*100),(x+2500*q,y-2500*q,z*100),ignore)
            if a and b:rows.append({'along_m':s,'z_m':z,'width_m':(a.to_tuple()[3]+b.to_tuple()[3])/100})
    return {'minimum_m':min(r['width_m'] for r in rows),'samples':rows}


def measure_planned_gap(world,actors,gate,entry):
    ignore=[a for a in actors if a.get_actor_label() not in (gate+'_West',gate+'_East')]
    samples=[]
    for section in entry['proposed_planes']:
        a,b=section['a_ue_m'],section['b_ue_m'];z=section['z_m']
        dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy);dx/=length;dy/=length
        mid=((a[0]+b[0])*50,(a[1]+b[1])*50,z*100)
        hit_a=trace(world,mid,((a[0]-dx)*100,(a[1]-dy)*100,z*100),ignore)
        hit_b=trace(world,mid,((b[0]+dx)*100,(b[1]+dy)*100,z*100),ignore)
        if not hit_a or not hit_b:raise RuntimeError('Missing native shore hit for '+gate)
        samples.append({'z_m':z,'width_m':(hit_a.to_tuple()[3]+hit_b.to_tuple()[3])/100,
            'a_ue_m':a,'b_ue_m':b})
    return {'minimum_m':min(x['width_m'] for x in samples),'samples':samples}


def build_main():
    source='/Game/FormationHarbor/Maps/FormationLake_Compact'
    dest=BASE+'/FormationLake_StaticV20_Review'
    plan=json.loads((ROOT/'configs/gate_plan.json').read_text(encoding='utf-8'))
    if not E.does_asset_exist(dest):
        if not E.duplicate_asset(source,dest):raise RuntimeError('Cannot duplicate main map')
    if not L.load_level(dest):raise RuntimeError('Cannot load duplicated main map')
    actors=L.get_all_level_actors();moves=[m for g in ('Gate01','Gate02') for m in plan[g]['moves']]
    by_name={m['actor']:m for m in moves}
    for actor in actors:
        label=actor.get_actor_label()
        if label in by_name:actor.set_actor_location(u.Vector(*(x*100 for x in by_name[label]['to_ue_m'])),False,False)
        if isinstance(actor,u.FormationWater):actor.set_editor_property('wave_scale',1.0)
        if label=='Goal_NE':actor.set_actor_location(u.Vector(2500,2700,0),False,False)
    L.save_current_level();L.load_level(dest);u.FormationWater.finish_asset_compilation()
    actors=L.get_all_level_actors();world=L.get_editor_world()
    after={g:measure_planned_gap(world,actors,g,plan[g]) for g in ('Gate01','Gate02')}
    (OUT/'native_gate_measurements.json').write_text(json.dumps(after,indent=2),encoding='utf-8')
    for gate,target in [('Gate01',8.),('Gate02',7.)]:
        if abs(after[gate]['minimum_m']-target)>.02:raise RuntimeError('Native gate dimension mismatch '+gate)
    return {'id':'main','source_map':source,'map':dest,'before':{g:plan[g]['original_minimum'] for g in after},
        'after':after,'actor_moves':moves,'goal':[25.,-27.],'start':[-24.587,27.],
        'start_yaw_deg':-45.,'view_half_extent_m':45.,'dynamic_obstacles':[],
        'static_only':True,'waves':1.0,'dimensions_method':plan['method']}


def build_benchmarks():
    spec=json.loads((ROOT/'configs/benchmark_scenes_reference.json').read_text(encoding='utf-8'))
    rows=[]
    for original in spec['scenes']:
        scene=dict(original);source=scene['map'];dest=BASE+'/'+source.rsplit('/',1)[1]+'_StaticV20'
        if not E.does_asset_exist(dest):
            if not E.duplicate_asset(source,dest):raise RuntimeError('Cannot duplicate '+source)
        L.load_level(dest);fixed=[];removed_sequences=[]
        for actor in L.get_all_level_actors():
            if isinstance(actor,u.LevelSequenceActor):
                removed_sequences.append(actor.get_actor_label());L.destroy_actor(actor)
            elif isinstance(actor,u.FormationWater):actor.set_editor_property('wave_scale',1.0)
            elif actor.actor_has_tag(u.Name('DynamicObstacle')) or actor.get_actor_label().startswith('MovingObstacle_'):
                p=actor.get_actor_location()
                actor.tags=[tag for tag in actor.tags if str(tag)!='DynamicObstacle']+[u.Name('StaticV20FixedObstacle')]
                actor.set_actor_tick_enabled(False)
                # Keep the existing colliding body at its saved phase-zero pose.
                for c in actor.get_components_by_class(u.PrimitiveComponent):
                    c.set_simulate_physics(False);c.set_mobility(u.ComponentMobility.STATIC)
                fixed.append({'name':actor.get_actor_label(),'client_m':[p.x/100,-p.y/100,p.z/100]})
        L.save_current_level();L.load_level(dest)
        actors=L.get_all_level_actors()
        if any(isinstance(a,u.LevelSequenceActor) for a in actors):raise RuntimeError('Movement sequence survived')
        scene.update(source_map=source,map=dest,dynamic_obstacles=[],fixed_obstacles=fixed,
            removed_sequences=removed_sequences,static_only=True,waves=1.0)
        rows.append(scene)
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True);E.make_directory(BASE)
    main_map=build_main();bench=build_benchmarks()
    manifest={'revision':'static_v20_gates8_7_20261020','map_approval':'pending',
        'training_started':False,'gate01_target_m':8.0,'gate02_target_m':7.0,
        'main':main_map,'benchmarks':bench}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'configs/maps.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('STATIC_V20_MAPS_BUILT '+json.dumps({'gate1':main_map['after']['Gate01']['minimum_m'],
        'gate2':main_map['after']['Gate02']['minimum_m'],'maps':5,'training_started':False}))


try:main()
except Exception:
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'build_error.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
