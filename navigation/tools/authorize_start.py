"""Record a later explicit training instruction, only after successful review."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from contract import fingerprint,OUT

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--authorization-note',required=True,
        help='The later human instruction to start this prepared revision; do not reuse old authorization.')
    args=parser.parse_args()
    cfg=json.loads((ROOT/'configs/training.json').read_text(encoding='utf-8'))
    if not cfg.get('training_enabled',False):raise RuntimeError('Current request is adjustment only; training remains paused.')
    proof=json.loads((OUT/'preflight.json').read_text(encoding='utf-8'))
    current=fingerprint()
    if not proof['passed'] or proof['source_contract']!=current['fingerprint']:
        raise RuntimeError('Rerun preflight on the final enabled configuration before recording start.')
    receipt=dict(human_accepted=True,human_authorized_training=True,authorization=args.authorization_note,
        fingerprint=current['fingerprint'],training_maps=['main'],validation_only_maps=cfg['validation_only_maps'])
    path=OUT/'map_approval.json'
    with path.open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2,ensure_ascii=False)
    print(path)
if __name__=='__main__':main()
