"""40D lower navigation and 45D upper formation reference entry point."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'client/src'),str(ROOT/'navigation')]
# Fix the native package before the original navigation modules are imported.
from lake import config as _native_config
from lake import pid as _native_pid

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['check','train','evaluate'])
    p.add_argument('--config',type=Path,default=ROOT/'configs/formation.json')
    p.add_argument('--scene',choices=['4-01','4-02','4-03','4-04'],default='4-04')
    p.add_argument('--episodes',type=int,default=10)
    p.add_argument('--out',type=Path,default=ROOT/'runs/formation')
    p.add_argument('--actor',type=Path,default=ROOT/'checkpoints/formation.pt')
    p.add_argument('--resume',type=Path)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    import torch
    import numpy as np
    from formation.configuration import validate
    config=validate(json.loads(a.config.read_text('utf-8')))
    if a.episodes<1:p.error('--episodes must be positive')
    if a.command=='check':
        from agent import Actor
        from formation import numeric_td3
        from formation.td3 import TD3Settings
        actor=Actor();obs=torch.zeros(4,40);obs[:,:30]=1
        assert actor(obs).shape==(4,2)
        upper=numeric_td3.TD3(45,np.array([-5.,-5.]),np.array([5.,5.]),TD3Settings(**config['nonleader']['td3']),True,'cpu',3.,5.,.2,None)
        assert upper.obs_dim==45
        print(json.dumps(dict(navigation_observation_size=40,upper_observation_size=45,team_size=4,code_check=True)))
        return
    if a.out.exists():p.error('--out must be a fresh directory')
    if not (ROOT/'checkpoints/navigation.pt').is_file():p.error('Supply the frozen 40D navigation checkpoint at checkpoints/navigation.pt')
    torch.set_num_threads(1)
    from paper_runtime.scenes import install as install_scene
    scene=install_scene(a.scene,a.out)
    from paper_runtime.navigation40 import install
    Backend,Navigation,contract=install(ROOT,ROOT/'configs',include_leader_apf=True)
    from formation.training import StageTrainer
    # Mission geometry matches the selected scene; retain 5m initial spacing.
    start=scene['start'];anchor=start[0][:2]
    config['mission']['initial_poses']=[[anchor[0]+(x-anchor[0])*5/3,anchor[1]+(y-anchor[1])*5/3,h] for x,y,h in start]
    backend=Backend(config,'nonleader');navigation=Navigation(backend)
    trainer=StageTrainer(config,'nonleader',navigation,backend,a.device)
    assert trainer.agent.obs_dim==45
    try:
        if a.command=='train':
            config['nonleader']['training']['episodes']=a.episodes
            if a.resume:trainer.restore(torch.load(a.resume,map_location='cpu',weights_only=True))
            trainer.run(a.out)
        else:
            from evaluation.native_contact import install_environment_contract
            install_environment_contract()
            checkpoint=torch.load(a.actor,map_location='cpu',weights_only=True)
            trainer.agent.actor.load_state_dict(checkpoint['actor'],strict=True)
            trainer.agent.actor.eval().requires_grad_(False)
            a.out.mkdir(parents=True)
            from evaluation.runner import evaluate
            evaluate(trainer,backend,a.out,a.episodes)
    finally:backend.close()

if __name__=='__main__':main()
