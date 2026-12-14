"""Fixed map-relative diagnostics; never used to compute rewards or actions."""
from pathlib import Path
import json,numpy as np
ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/'map_plan.json').read_text('utf-8'))
CENTERS=np.array([s['center'] for s in PLAN['sections']]);AXIS=CENTERS[-1]-CENTERS[0];AXIS/=np.linalg.norm(AXIS)
PROGRESS=CENTERS@AXIS;NORMAL=np.array([-AXIS[1],AXIS[0]])
DEFINITION='v3: actual fleet centroid along three gate centers; open reaches exclude 6m before/after each throat; time>20s and leader>10m from goal; collinear covariance eigenvalue ratio<0.05'
def regional_quality(rows,goal):
 t=np.array([r['time_s'] for r in rows]);dt=np.diff(t);p=np.array([r['positions'] for r in rows])[1:]
 s=p.mean(1)@AXIS;gate=(t[1:]>20)&(np.linalg.norm(p[:,0]-goal,axis=1)>10)
 line=np.array([r['minor_major_variance_ratio']<.05 for r in rows[1:]])
 error=np.array([r['mean_absolute_error_m'] for r in rows[1:]])
 transverse=p@NORMAL;width=transverse.max(1)-transverse.min(1)
 masks={name:abs(s-v)<=6 for name,v in zip(('entry','middle','exit'),PROGRESS)}
 masks['wide_first']=(s>PROGRESS[0]+6)&(s<PROGRESS[1]-6)
 masks['wide_second']=(s>PROGRESS[1]+6)&(s<PROGRESS[2]-6)
 masks['wide']=masks['wide_first']|masks['wide_second'];result={}
 for name,m in masks.items():
  mask=gate&m;seconds=float(dt[mask].sum());result[name+'_observed_s']=seconds
  for key,v in [('line_fraction',line),('width_m',width),('spacing_error_m',error)]:result[name+'_'+key]=float(np.average(v[mask],weights=dt[mask])) if seconds else None
 result['definition']=DEFINITION;return result
def aggregate(metrics):
 result={};rows=[r['fixed_region'] for r in metrics]
 for name in ('entry','middle','exit','wide_first','wide_second','wide'):
  valid=[r for r in rows if r[name+'_observed_s']>=5];result[name+'_covered_episodes']=len(valid)
  for field in ('line_fraction','width_m','spacing_error_m'):result[name+'_'+field]=float(np.mean([r[name+'_'+field] for r in valid])) if valid else None
 return result
def motion_quality(rows,controls):
 if len(rows)<2:return dict(stall_turn_boat_s=0.,apf_fraction=0.)
 t=np.array([r['time_s'] for r in rows]);dt=np.diff(t);p=np.array([r['positions'] for r in rows]);yaw=np.unwrap(np.array([r['headings'] for r in rows]),axis=0)
 speed=np.linalg.norm(np.diff(p,axis=0),axis=-1)/dt[:,None];omega=np.diff(yaw,axis=0)/dt[:,None]
 stalled=(speed[:,1:]<.08)&(np.abs(omega[:,1:])>.10)
 return dict(stall_turn_boat_s=float(np.dot(dt,stalled.sum(1))),apf_fraction=controls['changed_boats']/max(1,3*controls['calls']))
