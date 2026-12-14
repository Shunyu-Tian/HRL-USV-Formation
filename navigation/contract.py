"""Bind human map acceptance to exact source, cases and saved native assets."""
import hashlib,json
from pathlib import Path
from paths import ROOT,OUT

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def fingerprint():
    paths=list(ROOT.rglob('*.py'))+list((ROOT/'configs').glob('*.json'))
    paths += [ROOT.parent/'static_v20_monitor'/name for name in ('supervise.py','start_workflow.ps1')]
    maps=json.loads((ROOT/'configs/maps.json').read_text(encoding='utf-8'))
    for scene in [maps['main'],*maps['benchmarks']]:
        paths.append(Path('F:/holoocean/engine/Content')/(scene['map'].removeprefix('/Game/')+'.umap'))
        geom=OUT/'maps'/(scene['id']+'_geometry.json');paths.append(geom)
        for asset in json.loads(geom.read_text(encoding='utf-8'))['meshes']:
            if asset.startswith('/Game/'):
                paths.append(Path('F:/holoocean/engine/Content')/(asset.removeprefix('/Game/').split('.')[0]+'.uasset'))
    paths+=list((OUT/'prepared').glob('*_cases.json'))+list((OUT/'prepared/distance_fields').glob('*.npz'))+[OUT/'prepared/start_pools.json',OUT/'prepared/initial.pt',OUT/'prepared/route_geometry.json']
    if (OUT/'prepared/spatial_task_geometry.json').exists():paths.append(OUT/'prepared/spatial_task_geometry.json')
    entries={str(p):sha(p) for p in sorted(set(paths))}
    digest=hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest()
    return dict(fingerprint=digest,files=entries)

def require_approval():
    if not json.loads((ROOT/'configs/training.json').read_text(encoding='utf-8')).get('training_enabled',False):
        raise RuntimeError('配置调整完成后仍保持暂停；当前没有恢复正式训练。')
    path=OUT/'map_approval.json'
    if not path.exists():raise RuntimeError('地图尚未由用户验收；训练入口已停止，尚未创建训练进程或经验池。')
    receipt=json.loads(path.read_text(encoding='utf-8'))
    if receipt.get('human_accepted') is not True or receipt.get('human_authorized_training') is not True or receipt.get('fingerprint')!=fingerprint()['fingerprint']:
        raise RuntimeError('源码/地图/距离场/初始模型与本次已核对的启动版本不一致，请核对版本指纹。')
    return receipt
