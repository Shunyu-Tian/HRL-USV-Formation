"""Source, unit, native PD and data-contract preflight. Never starts training."""
import hashlib,json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from paths import OUT
from contract import fingerprint
from run import config
from observation import SIZE,SCHEMA

def main():
    cfg=config()
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    with (OUT/'unit_tests.txt').open('w',encoding='utf-8') as stream:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    if not result.wasSuccessful():raise RuntimeError('Behavioral tests failed; see unit_tests.txt')
    if not cfg.get('fresh_training',True):
        from verify_continuation import verify_continuation
        proof=verify_continuation(cfg,result.testsRun)
        current=fingerprint()
        proof.update(source_contract=current['fingerprint'],training_enabled=cfg['training_enabled'])
        (OUT/'preflight.json').write_text(json.dumps(proof,indent=2,ensure_ascii=False),encoding='utf-8')
        (OUT/'prepared/review_contract.json').write_text(json.dumps(current,indent=2),encoding='utf-8')
        print(json.dumps(proof,indent=2,ensure_ascii=False))
        return
    initial=torch.load(OUT/'prepared/initial.pt',weights_only=True)
    assert initial['updates']==0 and initial['observation_size']==SIZE and initial['schema']==SCHEMA
    assert not initial['actor_optimizer']['state'] and not initial['critic_optimizer']['state']
    native=json.loads((OUT/'pd_review_060/summary.json').read_text())
    assert native['native_physics'] and native['waves']==1 and len(native['results'])==20
    assert all(r['collisions']==0 for r in native['results'])
    assert all(r['stopped'] for r in native['results'] if r['case']=='brake')
    assert all(r['speed_peak']<.62 for r in native['results'])
    assert all(r['yaw_abs_peak']<.5 for r in native['results'])
    identity=json.loads((OUT/'pd_review_060/identity.json').read_text())
    for name in ['lake/pd.py','agent.py','action_constraints.py','environment.py','observation.py','reward.py','configs/training.json']:
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==identity['active_source_sha256'][name]
    smoke=json.loads((OUT/'native_pipeline_060/summary.json').read_text())
    assert smoke['passed'] and smoke['training_started'] is False
    old=Path('F:/HoloOcean_Runs/static_v20_route_recovery_20261020')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assets=json.loads((old/'prepared/review_contract.json').read_text())['files']
    native_assets={p:h for p,h in assets.items() if Path(p).suffix.lower() in ('.umap','.uasset')}
    assert native_assets and all(sha(Path(p))==h for p,h in native_assets.items())
    cases={p.name:sha(p) for p in (OUT/'prepared').glob('*_cases.json')}
    assert all(sha(old/'prepared'/p)==h for p,h in cases.items())
    current=fingerprint()
    proof=dict(passed=True,tests_run=result.testsRun,source_contract=current['fingerprint'],
        observation_size=SIZE,schema=SCHEMA,official_initial_updates=0,training_started=False,
        training_enabled=cfg['training_enabled'],training_maps=['main'],heldout_used=False,
        original_validation_case_hashes=cases,native_assets_unchanged=len(native_assets),
        native_control_runs=20,native_pipeline_checks=smoke,
        acceptance_target_achieved=False,old_EP1772_checkpoint_unchanged=
        sha(old/'training/latest.pt')=='5de6ab850d66880e465b83f2b42212f2d362e8b447b5f48c009379e0764cf9e7')
    assert proof['old_EP1772_checkpoint_unchanged']
    (OUT/'preflight.json').write_text(json.dumps(proof,indent=2,ensure_ascii=False),encoding='utf-8')
    (OUT/'prepared/review_contract.json').write_text(json.dumps(current,indent=2),encoding='utf-8')
    print(json.dumps(proof,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
