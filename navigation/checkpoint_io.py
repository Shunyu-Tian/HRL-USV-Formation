"""Durable checkpoints and append-only runtime evidence for one learner."""
from datetime import datetime,timezone,timedelta
import hashlib,json,os,shutil
from pathlib import Path
import torch

def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()
def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2);stream.flush();os.fsync(stream.fileno())
    temp.replace(path)
def event(folder,kind,**fields):
    value=dict(fields);value.update(at=now(),kind=kind);folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'events.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(value,ensure_ascii=False)+'\n')
    return value
def _copy_synced(source,target):
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True);temp=target.with_suffix(target.suffix+'.tmp')
    with Path(source).open('rb') as src,temp.open('wb') as dst:
        shutil.copyfileobj(src,dst,1024*1024);dst.flush();os.fsync(dst.fileno())
    temp.replace(target)
def manifest_path(path):return Path(str(path)+'.manifest.json')
def previous_path(path):return Path(path).with_name(Path(path).stem+'.previous'+Path(path).suffix)

def save(path,data,reason='periodic',promotion=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);manifest=manifest_path(path)
    if path.exists():
        # Retain only a verified old generation; never replace a good fallback
        # with a known damaged latest file.
        previous=previous_path(path);valid=True
        if manifest.exists():
            meta=json.loads(manifest.read_text(encoding='utf-8'));valid=sha(path)==meta['sha256']
        if valid:
            _copy_synced(path,previous)
            atomic_json(manifest_path(previous),dict(sha256=sha(previous),file=previous.name))
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        torch.save(data,stream);stream.flush();os.fsync(stream.fileno())
    temp.replace(path)
    meta=dict(file=path.name,sha256=sha(path),bytes=path.stat().st_size,episode=data['episode'],steps=data['steps'],
        last_complete_episode=data.get('last_complete_episode',data['episode']),updates=data['agent']['updates'],
        stage=data['curriculum']['stage'],replay_size=data['replay']['size'],contract=data['contract'],
        segment=data.get('segment'),reason=reason,at=now())
    meta['success_replay_size']=data['replay'].get('success_size',0)
    meta['her_added']=data['replay'].get('her_added',0)
    atomic_json(manifest,meta)
    if reason=='promotion' or promotion is not None:
        before=promotion['from_stage'];after=promotion['to_stage']
        immutable=path.parent/'handoffs'/f'stage_{before:02d}_to_{after:02d}_ep{data["episode"]:06d}_{meta["sha256"][:12]}.pt'
        if not immutable.exists():_copy_synced(path,immutable)
        assert sha(immutable)==meta['sha256'],'Promotion checkpoint copy differs'
        restored=torch.load(immutable,weights_only=False)
        # EP300 retains valid peek history for the newly unlocked level.
        assert restored['curriculum']['stage']==after
        assert restored['curriculum']['recent']==data['curriculum']['recent']
        assert restored['curriculum']['history']==data['curriculum']['history']
        assert restored['episode']==data['episode'] and restored['steps']==data['steps']
        assert restored['agent']['updates']==data['agent']['updates'] and restored['replay']['size']==data['replay']['size']
        meta['handoff_file']=str(immutable);meta['promotion']=promotion;meta['readback_verified']=True
        atomic_json(manifest,meta)
    if reason=='resume':
        immutable=path.parent/'resumes'/f'{data.get("segment","resume")}_ep{data["episode"]:06d}_{meta["sha256"][:12]}.pt'
        if not immutable.exists():_copy_synced(path,immutable)
        assert sha(immutable)==meta['sha256'],'Resume checkpoint copy differs'
        meta['resume_file']=str(immutable);atomic_json(manifest,meta)
    event(path.parent,'checkpoint_committed',**meta)
    return meta

def load(path,expected_contract=None):
    errors=[]
    for candidate in [Path(path),previous_path(path)]:
        try:
            if not candidate.exists():raise FileNotFoundError(candidate)
            manifest=manifest_path(candidate)
            if manifest.exists():
                meta=json.loads(manifest.read_text(encoding='utf-8'))
                if sha(candidate)!=meta['sha256']:raise ValueError('Checkpoint SHA-256 differs')
            data=torch.load(candidate,weights_only=False)
            if expected_contract is not None and data['contract']!=expected_contract:raise ValueError('Checkpoint contract differs')
            if not all(k in data for k in ['agent','replay','curriculum','episode','steps','torch_rng','numpy_rng','python_rng']):
                raise ValueError('Incomplete training checkpoint')
            recovery=dict(file=str(candidate),fallback=candidate!=Path(path),errors=errors,sha256=sha(candidate))
            return data,recovery
        except Exception as exc:errors.append(dict(file=str(candidate),error=repr(exc)))
    raise RuntimeError('No valid compatible training checkpoint: '+json.dumps(errors,ensure_ascii=False))
