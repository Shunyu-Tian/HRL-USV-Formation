"""EP300 near-to-far schedule on registered starts from the CURRENT map."""
from copy import deepcopy
import math
import numpy as np

class Curriculum:
    def __init__(self,config,pools):
        self.cfg=config['curriculum'];self.bins=self.cfg['geodesic_bins_m'];self.scene_index=0
        if self.cfg['scene_sequence']!=['main']:raise ValueError('Only main can train')
        self.table=pools['ep300_start_table']
        if len(self.table['levels'])!=7 or any(len(p)!=60 for p in self.table['levels']):raise ValueError('Expected seven registered pools of 60')
        self.index={'main':self.table['levels']+[[self.table['official']]]}
        self.stage=0;self.current_cases=0;self.history=[[] for _ in self.bins]
        self.last_promotion=None;self.rng=np.random.default_rng(config['seed']+1)
        self.route_options=self.cfg.get('route_sampling',{})
        self.route_history={}
        self.spatial_options=self.cfg.get('spatial_tasks',{})
        self.spatial=None;self.spatial_seen_starts={};self.spatial_seen_goals={};self.official_rehearsal=[]
        self.focus_options=self.cfg.get('route_focus',{})
        self.focus_pool=pools.get('gate01_focus_cases',[]);self.focus_history=[];self.focus_cases=0
        if self.focus_options.get('enabled'):
            if not self.spatial_options.get('enabled') or not self.focus_pool:
                raise ValueError('Route focus requires main-map spatial tasks and a registered training pool')
            if not 0<self.focus_options['fraction']<1-self.spatial_options.get('official_rehearsal_fraction',.2):
                raise ValueError('Focus must leave both official and general spatial rehearsal')
            if any(c['route_family']!='Gate01_West' or c['stage']!=4 or not c.get('route_focus') for c in self.focus_pool):
                raise ValueError('Unexpected focus route or level')
        if self.route_options.get('enabled') and any('route_code' not in c for pool in self.table['levels'] for c in pool):
            raise ValueError('Route curriculum needs audited main-map geometry labels')
    @property
    def scene(self):return 'main'
    @property
    def recent(self):return self.history[self.stage]
    def window_size(self,stage=None):
        stage=self.stage if stage is None else stage
        if stage<self.cfg.get('window_change_from_stage',0):
            return self.cfg['previous_recent_window']
        return self.cfg['recent_window']
    def promotion_threshold(self):
        return (self.cfg['relaxed_promote_success'] if self.current_cases>=self.cfg['relaxed_after_current_cases']
                else self.cfg['promote_success'])
    def sample(self):
        if self.spatial_options.get('enabled'):return self._sample_spatial()
        q=self.rng.random();stage=self.stage;kind='current'
        if stage==7:
            if q<.6:level=7
            elif q<.85:level=int(self.rng.integers(4,7));kind='review'
            else:level=int(self.rng.integers(0,7));kind='review'
        elif q<.65 or (stage==0 and q<.9):level=stage
        elif q>=.9:level=stage+1;kind='peek'
        else:
            if self.route_options.get('enabled') and stage>=3 and self.rng.random()<self.route_options.get('recent_review_fraction',.8):
                level=int(self.rng.integers(max(0,stage-2),stage))
            else:level=int(self.rng.integers(0,stage))
            kind='review'
        if level==7:
            case=deepcopy(self.table['official'])
            if self.rng.random()<.3:
                jitter=self.table['official_jitter']
                case.update(jitter[int(self.rng.integers(len(jitter)))])
                case['yaw_deg']+=float(self.rng.uniform(-20,20))
            case['official']=True
        else:
            pool=self.table['levels'][level];candidates=pool;route_selected=False
            if self.route_options.get('enabled') and level>=2 and self.rng.random()<self.route_options.get('detour_fraction',.8):
                groups={}
                for candidate in pool:
                    if candidate['route_code']>0:groups.setdefault(candidate['route_code'],[]).append(candidate)
                if groups:
                    families=sorted(groups);weights=[]
                    for family in families:
                        history=self.route_history.get(f'{level}:{family}',[])
                        failure=1-sum(history)/len(history) if len(history)>=8 else .5
                        weights.append(1+2*failure)
                    weights=np.asarray(weights);prob=.5/len(families)+.5*weights/weights.sum()
                    family=int(self.rng.choice(families,p=prob));candidates=groups[family];route_selected=True
            case=dict(candidates[int(self.rng.integers(len(candidates)))])
            case['route_stratified_sample']=route_selected
            case['yaw_deg']=case['bearing_to_goal_deg']+float(self.rng.uniform(-90,90));case['official']=False
        case.update(stage=level,curriculum_stage=self.stage,sampling_kind=kind)
        return case
    def _sample_spatial(self):
        choice=self.rng.random();official_fraction=self.spatial_options.get('official_rehearsal_fraction',.2)
        if choice<official_fraction:
            case=deepcopy(self.table['official']);case.update(self.table['official_jitter'][int(self.rng.integers(len(self.table['official_jitter'])))])
            case['yaw_deg']+=float(self.rng.uniform(-90,90))
            case.update(official=True,stage=7,curriculum_stage=self.stage,sampling_kind='official_rehearsal')
            return case
        if self.focus_options.get('enabled') and choice<official_fraction+self.focus_options['fraction']:
            case=deepcopy(self.focus_pool[int(self.rng.integers(len(self.focus_pool)))])
            case['yaw_deg']=(float(self.rng.uniform(-180,180)) if self.rng.random()<self.focus_options['full_heading_fraction']
                             else case['bearing_to_goal_deg']+float(self.rng.uniform(-self.focus_options['heading_jitter_deg'],self.focus_options['heading_jitter_deg'])))
            case.update(curriculum_stage=self.stage,sampling_kind='route_focus')
            return case
        if self.spatial is None:
            from spatial_tasks import SpatialTasks
            from paths import OUT
            self.spatial=SpatialTasks(OUT/'prepared')
        q=self.rng.random();level=self.stage;kind='current'
        if q>=.9 and self.stage<7:level=self.stage+1;kind='peek'
        elif q>=.65 and self.stage>0:level=int(self.rng.integers(max(0,self.stage-2),self.stage));kind='review'
        case=self.spatial.sample(self.rng,self.bins[level],level,detour_fraction=self.spatial_options.get('detour_fraction',.6))
        case.update(curriculum_stage=self.stage,sampling_kind=kind)
        return case
    def record(self,case,result):
        if case.get('sampling_kind')=='route_focus':
            self.focus_cases+=1;self.focus_history.append(dict(success=bool(result['success']),collision=bool(result['collision'])))
            self.focus_history=self.focus_history[-40:]
        if self.spatial_options.get('enabled') and case.get('sampling_kind')=='official_rehearsal':
            self.official_rehearsal.append(dict(success=bool(result['success']),collision=bool(result['collision'])))
            self.official_rehearsal=self.official_rehearsal[-40:];return False
        if case.get('spatial_task'):
            for key,dest in [('start_cell',self.spatial_seen_starts),('goal_cell',self.spatial_seen_goals)]:
                label=','.join(map(str,case[key]));dest[label]=dest.get(label,0)+1
        level=case['stage']
        if 'route_code' in case:
            key=f"{level}:{case['route_code']}"
            self.route_history.setdefault(key,[]).append(bool(result['success']))
            self.route_history[key]=self.route_history[key][-30:]
        self.history[level].append(dict(success=bool(result['success']),collision=bool(result['collision'])))
        self.history[level]=self.history[level][-self.window_size(level):]
        if level!=self.stage:return False
        self.current_cases+=1
        window=self.window_size()
        if self.stage==7 or len(self.recent)<window:return False
        threshold=self.promotion_threshold()
        wins=sum(v['success'] for v in self.recent);collisions=sum(v['collision'] for v in self.recent)
        if wins<math.ceil(window*threshold-1e-9) or collisions>self.cfg['promote_max_collisions']:return False
        self.last_promotion=dict(from_stage=self.stage,to_stage=self.stage+1,cases=window,successes=wins,
            collisions=collisions,current_level_cases=self.current_cases,threshold=threshold,forced=False)
        self.stage+=1;self.current_cases=0;return True
    def progress(self):
        threshold=self.promotion_threshold();window=self.window_size()
        return dict(stage=self.stage,stage_count=8,range_m=self.bins[self.stage],
            stage_kind='fullmap_random_goal' if self.spatial_options.get('enabled') else 'official_start' if self.stage==7 else 'registered_distance_bin',
            next_range_m=self.bins[self.stage+1] if self.stage<7 else None,
            window_cases=len(self.recent),window_size=window,successes=sum(e['success'] for e in self.recent),
            collisions=sum(e['collision'] for e in self.recent),required_successes=math.ceil(window*threshold-1e-9),
            maximum_collisions=self.cfg['promote_max_collisions'],current_level_cases=self.current_cases,
            pool_counts=([self.spatial_options.get('connected_safe_points',0)]*8 if self.spatial_options.get('enabled') else [60]*7+[1]),
            last_promotion=deepcopy(self.last_promotion),route_sampling=deepcopy(self.route_options),
            route_history={k:dict(cases=len(v),successes=sum(v)) for k,v in self.route_history.items()},
            spatial_tasks=deepcopy(self.spatial_options),spatial_start_cells=len(self.spatial_seen_starts),spatial_goal_cells=len(self.spatial_seen_goals),
            route_focus=dict(options=deepcopy(self.focus_options),total_cases=self.focus_cases,window_cases=len(self.focus_history),
                successes=sum(x['success'] for x in self.focus_history),collisions=sum(x['collision'] for x in self.focus_history)),
            official_rehearsal=dict(cases=len(self.official_rehearsal),success=sum(x['success'] for x in self.official_rehearsal),collision=sum(x['collision'] for x in self.official_rehearsal)))
    def state_dict(self):
        return dict(version=3,scene_index=0,stage=self.stage,current_cases=self.current_cases,
            history=deepcopy(self.history),recent=deepcopy(self.recent),rng=deepcopy(self.rng.bit_generator.state),
            last_promotion=deepcopy(self.last_promotion),route_history=deepcopy(self.route_history),
            spatial_options=deepcopy(self.spatial_options),spatial_seen_starts=deepcopy(self.spatial_seen_starts),
            focus_options=deepcopy(self.focus_options),focus_history=deepcopy(self.focus_history),focus_cases=self.focus_cases,
            spatial_seen_goals=deepcopy(self.spatial_seen_goals),official_rehearsal=deepcopy(self.official_rehearsal))
    def load_state_dict(self,d):
        if d.get('version')!=3 or d['scene_index']!=0 or not 0<=d['stage']<8:raise ValueError('Curriculum schema differs')
        if len(d['history'])!=8 or any(len(h)>self.window_size(level) or any(e['success'] and e['collision'] for e in h)
                                     for level,h in enumerate(d['history'])):
            raise ValueError('Invalid curriculum evidence')
        self.stage=d['stage'];self.current_cases=d['current_cases'];self.history=deepcopy(d['history'])
        self.rng.bit_generator.state=deepcopy(d['rng']);self.last_promotion=deepcopy(d['last_promotion'])
        self.route_history=deepcopy(d.get('route_history',{}))
        if d.get('spatial_options',{})!=self.spatial_options:raise ValueError('Spatial curriculum changed without explicit migration')
        if d.get('focus_options',{})!=self.focus_options:raise ValueError('Focus curriculum changed without explicit migration')
        self.focus_history=deepcopy(d.get('focus_history',[]));self.focus_cases=int(d.get('focus_cases',0))
        self.spatial_seen_starts=deepcopy(d.get('spatial_seen_starts',{}));self.spatial_seen_goals=deepcopy(d.get('spatial_seen_goals',{}))
        self.official_rehearsal=deepcopy(d.get('official_rehearsal',[]))
