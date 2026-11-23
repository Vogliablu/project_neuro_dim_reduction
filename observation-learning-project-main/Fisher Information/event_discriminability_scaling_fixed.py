#!/usr/bin/env python3
"""Event-related population discriminability, within-session matched neuron scaling.
Descriptive shrinkage squared Mahalanobis d^2, NOT continuous-stimulus Fisher information.
Each subset uses complete paired trials (no imputation); R/NR are balanced by subsampling.
"""
import argparse, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

def parse():
 p=argparse.ArgumentParser(description=__doc__)
 for x in ('trials','choice','feedback','out'):p.add_argument('--'+x,required=True)
 p.add_argument('--subject',default='Offenbach');p.add_argument('--role',default='observer',choices=['actor','observer','both'])
 p.add_argument('--fps',type=float,default=10);p.add_argument('--start',type=float,default=-2.95)
 p.add_argument('--pre',nargs=2,type=float,default=[-0.6,0.]);p.add_argument('--post',nargs=2,type=float,default=[0.,0.6])
 p.add_argument('--sizes',nargs='+',type=int,default=[2,5,10,15,20,30,40,50,60])
 p.add_argument('--repeats',type=int,default=100);p.add_argument('--min-neuron-trials',type=int,default=100)
 p.add_argument('--min-valid-fraction',type=float,default=.5);p.add_argument('--min-complete-trials',type=int,default=60)
 p.add_argument('--min-per-outcome',type=int,default=25);p.add_argument('--min-session-trials',type=int,default=100)
 p.add_argument('--fixed-max-neurons',type=int,default=20,help='Keep only sessions with successful subsets at this neuron count, for all comparisons and requested sizes <= this maximum. Set 0 to disable.')
 p.add_argument('--seed',type=int,default=17)
 return p.parse_args()

def window(a,ix,win,start,fps):
 t=start+np.arange(a.shape[1])/fps
 mask=(t>=win[0]-1e-8)&(t<win[1]-1e-8)
 if not mask.any():raise ValueError(f'No bins in {win}; available {t[0]} to {t[-1]}')
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning)
  return np.nanmean(np.asarray(a[ix][:,mask,:],dtype=np.float64),axis=1)

def d2(x,y):
 # Equal-size trials after balancing for between-outcome contrasts.
 if len(x)<3 or len(y)<3:return np.nan,np.nan
 delta=x.mean(0)-y.mean(0)
 centered=np.vstack([x-x.mean(0),y-y.mean(0)])
 try:
  cov=LedoitWolf().fit(centered).covariance_
  v=np.linalg.solve(cov,delta)
  full=float(delta@v)
  diagonal=float(np.sum(delta**2/np.maximum(np.diag(cov),1e-10)))
  return full,diagonal
 except np.linalg.LinAlgError:return np.nan,np.nan

def main():
 a=parse();rng=np.random.default_rng(a.seed);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 tr=pd.read_csv(a.trials);C=np.load(a.choice,mmap_mode='r');F=np.load(a.feedback,mmap_mode='r')
 if C.shape!=F.shape or C.ndim!=3:raise ValueError(f'array shapes differ: {C.shape} {F.shape}')
 for key in ['neural_index','session_id','subject','role','reward']:
  if key not in tr.columns:raise ValueError(f'Missing column: {key}')
 tr['ni']=pd.to_numeric(tr.neural_index,errors='raise').astype(int)
 if tr.ni.duplicated().any() or tr.ni.min()<0 or tr.ni.max()>=len(C):raise ValueError('Invalid neural_index')
 tr['role_clean']=tr.role.astype(str).str.lower().str.strip().replace({'0':'actor','1':'observer'})
 tr['reward_num']=pd.to_numeric(tr.reward,errors='coerce')
 tr=tr[tr.subject.astype(str).str.lower().eq(a.subject.lower())]
 if a.role!='both':tr=tr[tr.role_clean.eq(a.role)]
 if tr.empty:raise ValueError('No matching trials')
 results=[];qc=[]
 for (sid,role),g in tr.groupby(['session_id','role_clean'],sort=True):
  g=g.sort_values('trial' if 'trial' in g else 'ni');idx=g.ni.to_numpy()
  cp=window(C,idx,a.pre,a.start,a.fps);cq=window(C,idx,a.post,a.start,a.fps)
  fp=window(F,idx,a.pre,a.start,a.fps);fq=window(F,idx,a.post,a.start,a.fps)
  reward=g.reward_num.to_numpy();valid_r=np.isin(reward,[0,1]);valid=np.isfinite(cp)&np.isfinite(cq)&np.isfinite(fp)&np.isfinite(fq)
  # Same neurons across all four event windows; valid fraction assessed over reward-known trials.
  cover=valid[valid_r].sum(0) if valid_r.any() else np.zeros(C.shape[2],int)
  keep=(cover>=a.min_neuron_trials)&(cover>=np.ceil(valid_r.sum()*a.min_valid_fraction))
  # Exclude channels with constant responses across the four windows.
  for j in np.flatnonzero(keep):
   vals=np.concatenate([z[valid[:,j],j] for z in (cp,cq,fp,fq)])
   if len(vals)==0 or np.std(vals)<1e-10:keep[j]=False
  js=np.flatnonzero(keep)
  q={'session':sid,'role':role,'n_trials':len(g),'n_reward':int((reward==1).sum()),'n_nonreward':int((reward==0).sum()),'selected_neurons':len(js),'median_observed_neurons_per_trial':float(np.median(valid[:,js].sum(1))) if len(js) else 0}
  qc.append(q)
  print(f'QC {sid} {role}: trials={len(g)} neurons={len(js)}',flush=True)
  if len(g)<a.min_session_trials or not len(js):continue
  for n in a.sizes:
   if n>len(js):continue
   for rep in range(a.repeats):
    subset=rng.choice(js,n,replace=False)
    good=valid[:,subset].all(1)&valid_r
    ix=np.flatnonzero(good);ri=ix[reward[ix]==1];ni=ix[reward[ix]==0]
    if len(ix)<a.min_complete_trials:continue
    # Comparisons share the same trial subset, neuron subset and condition balancing.
    k=min(len(ri),len(ni))
    if k<a.min_per_outcome:continue
    ri=rng.choice(ri,k,replace=False);ni=rng.choice(ni,k,replace=False)
    balanced=np.concatenate([ri,ni]);rng.shuffle(balanced)
    pairs={
     'choice_pre_vs_post':(cq[balanced][:,subset],cp[balanced][:,subset]),
     'feedback_reward_pre_vs_post':(fq[ri][:,subset],fp[ri][:,subset]),
     'feedback_nonreward_pre_vs_post':(fq[ni][:,subset],fp[ni][:,subset]),
     'feedback_reward_vs_nonreward':(fq[ri][:,subset],fq[ni][:,subset]),
     'choice_vs_feedback_post':(cq[balanced][:,subset],fq[balanced][:,subset]),
    }
    for comparison,(x,y) in pairs.items():
     actual,diag=d2(x,y)
     results.append({'session':sid,'role':role,'comparison':comparison,'n_neurons':n,'repeat':rep,'n_complete_trials':len(ix),'n_reward_balanced':k,'n_nonreward_balanced':k,'d2_full':actual,'d2_diagonal':diag,'correlation_effect':actual-diag})
 pd.DataFrame(qc).to_csv(out/'session_qc.csv',index=False)
 columns=['session','role','comparison','n_neurons','repeat','n_complete_trials','n_reward_balanced','n_nonreward_balanced','d2_full','d2_diagonal','correlation_effect']
 res=pd.DataFrame(results,columns=columns);res.to_csv(out/'subset_results.csv',index=False)
 if not res.empty:
  if a.fixed_max_neurons>0:
   primary_sizes=sorted(set(n for n in a.sizes if n<=a.fixed_max_neurons))
   if a.fixed_max_neurons not in primary_sizes: raise ValueError('fixed-max-neurons must be included in --sizes')
   comparisons=sorted(res.comparison.unique())
   expected={(c,n) for c in comparisons for n in primary_sizes}
   eligible=[]
   for (sid,role),part in res.groupby(['session','role']):
    observed=set(zip(part.comparison,part.n_neurons))
    if expected.issubset(observed):eligible.append((sid,role))
   eligible_set=set(eligible)
   primary=res[res.apply(lambda r:(r['session'],r['role']) in eligible_set and r['n_neurons'] in primary_sizes,axis=1)].copy()
   primary.to_csv(out/'fixed_cohort_subset_results.csv',index=False)
   fixed_per_session=primary.groupby(['session','role','comparison','n_neurons'],as_index=False).agg(d2_full=('d2_full','mean'),d2_diagonal=('d2_diagonal','mean'),correlation_effect=('correlation_effect','mean'),n_subsets=('repeat','count'),median_complete_trials=('n_complete_trials','median'))
   fixed_per_session.to_csv(out/'fixed_cohort_session_scaling.csv',index=False)
   fixed_group=fixed_per_session.groupby(['role','comparison','n_neurons'],as_index=False).agg(mean_d2_full=('d2_full','mean'),mean_d2_diagonal=('d2_diagonal','mean'),mean_correlation_effect=('correlation_effect','mean'),sd_session_d2=('d2_full','std'),n_sessions=('session','nunique')) if not fixed_per_session.empty else pd.DataFrame()
   fixed_group.to_csv(out/'fixed_cohort_group_scaling.csv',index=False)
   pd.DataFrame(eligible,columns=['session','role']).to_csv(out/'fixed_cohort_sessions.csv',index=False)
   print(f'FIXED COHORT: {len(eligible)} session-role groups; sizes={primary_sizes}',flush=True)
  per_session=res.groupby(['session','role','comparison','n_neurons'],as_index=False).agg(d2_full=('d2_full','mean'),d2_diagonal=('d2_diagonal','mean'),correlation_effect=('correlation_effect','mean'),n_subsets=('repeat','count'),median_complete_trials=('n_complete_trials','median'))
  per_session.to_csv(out/'session_scaling.csv',index=False)
  group=per_session.groupby(['role','comparison','n_neurons'],as_index=False).agg(mean_d2_full=('d2_full','mean'),mean_d2_diagonal=('d2_diagonal','mean'),mean_correlation_effect=('correlation_effect','mean'),sd_session_d2=('d2_full','std'),n_sessions=('session','nunique'))
  group.to_csv(out/'group_scaling.csv',index=False)
  print(f'Saved {len(res)} subset comparisons; {len(per_session)} session-by-size summaries',flush=True)
 else:print('No eligible subsets. Check session_qc.csv and consider reducing sizes/min-complete-trials.',flush=True)
 print('OUTPUT:',out,flush=True)
if __name__=='__main__':main()
