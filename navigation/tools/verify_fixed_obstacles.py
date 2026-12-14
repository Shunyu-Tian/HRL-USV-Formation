"""Twenty native simulated seconds, unchanged fixed obstacles in scene four."""
import json,sys,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from environment import NativeSession,scenes,OUT
PATH=OUT/'maps/fixed_obstacles_runtime.json'
class ObservedSession(NativeSession):
    def _engine_arguments(self):
        return super()._engine_arguments()+['-StaticV20Evidence='+PATH.as_posix(),
            '-ExecCmds=py '+(ROOT/'tools/observe_static_runtime.py').as_posix()]
def main():
    if PATH.exists():raise FileExistsError('Preserve previous fixed obstacle evidence')
    with ObservedSession(scenes()['dynamic']) as lake:
        for _ in range(1200):lake.step({})
    data=json.loads(PATH.read_text(encoding='utf-8'))
    if 'error' in data:raise RuntimeError(data['error'])
    samples=data['samples'];assert len(samples)>20 and samples[-1]['t']-samples[0]['t']>18
    movement={}
    for name in ['MovingObstacle_01','MovingObstacle_02','MovingObstacle_03']:
        poses=[s['positions'][name] for s in samples];movement[name]=max(math.dist(p,poses[0]) for p in poses)
    assert all(v<1e-5 for v in movement.values()) and all(s['sequence_actors']==0 for s in samples)
    result=dict(passed=True,observed_seconds=samples[-1]['t']-samples[0]['t'],maximum_displacement_m=movement,sequence_actors=0)
    (OUT/'maps/fixed_obstacles_verified.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
