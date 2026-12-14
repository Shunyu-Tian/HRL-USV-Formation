"""In-game read-only evidence of the three fixed bodies and absent sequences."""
import json,re,traceback
from pathlib import Path
import unreal as u
command=u.SystemLibrary.get_command_line()
output=Path(re.search(r'-StaticV20Evidence=([^ ]+)',command).group(1))
world_name='USV_Test04_DynamicObstacles_StaticV20';samples=[];last=-1.;callback=None
def tick(delta):
    global last
    try:
        worlds=[w for w in u.ObjectIterator(u.World) if w.get_name()==world_name]
        if not worlds:return
        world=worlds[0];t=u.GameplayStatics.get_time_seconds(world)
        if t-last<.45:return
        last=t;actors=u.GameplayStatics.get_all_actors_of_class(world,u.Actor);positions={}
        for actor in actors:
            name=actor.get_actor_label()
            if name.startswith('MovingObstacle_'):
                p=actor.get_actor_location();positions[name]=[p.x/100,-p.y/100,p.z/100]
        samples.append(dict(t=t,positions=positions,sequence_actors=sum(isinstance(a,u.LevelSequenceActor) for a in actors)))
        output.write_text(json.dumps(dict(samples=samples)),encoding='utf-8')
    except Exception:
        output.write_text(json.dumps(dict(error=traceback.format_exc())),encoding='utf-8');u.unregister_slate_post_tick_callback(callback)
callback=u.register_slate_post_tick_callback(tick)
