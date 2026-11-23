#!/usr/bin/env python3
"""Trial-level ACC history/token encoding, captured-polls-conditioned outcome crossnobis, and covariance.
No assumptions that the resulting distances are Fisher information or redundancy.
"""
import argparse, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS=['cv_d2_full','cv_d2_diagonal','covariance_contribution','noise_corr_mean','signal_aligned_noise','signal_aligned_noise_fraction']

def cli():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['trials','choice','feedback','out']:p.add_argument('--'+name,required=True)
 p.add_argument('--poll-column',default='touched_polls');p.add_argument('--trial-column',default='trial')
 p.add_argument('--poll-low',type=float,default=9);p.add_argument('--poll-high',type=float,default=10)
 p.add_argument('--history-max',type=int,default=4);p.add_argument('--history-source',choices=['compute','column'],default='compute');p.add_argument('--history-column',default='nr_history')
 p.add_argument('--source-enrichment',action='store_true',help='Read poll column from behavior_source and behavior_csv_row when absent; verify trial/reward')
 p.add_argument('--start',type=float,default=-2.95);p.add_argument('--fps',type=float,default=10)
 p.add_argument('--pre',nargs=2,type=float,default=[-.6,0]);p.add_argument('--post',nargs=2,type=float,default=[0,.6])
 p.add_argument('--sizes',nargs='+',type=int,default=[5,10,20]);p.add_argument('--repeats',type=int,default=30);p.add_argument('--folds',type=int,default=5)
 p.add_argument('--min-neuron-trials',type=int,default=80);p.add_argument('--min-valid-fraction',type=float,default=.5)
 p.add_argument('--min-cell',type=int,default=12);p.add_argument('--min-regression-trials',type=int,default=60)
 p.add_argument('--ridge',type=float,default=10);p.add_argument('--seed',type=int,default=2026)
 return p.parse_args()

def enrich(df,a):
 if a.poll_column in df and pd.to_numeric(df[a.poll_column],errors='coerce').notna().mean()>.5:return df
 if not a.source_enrichment:
  if a.poll_column not in df:raise ValueError(f'Missing {a.poll_column}; enable --source-enrichment')
  return df
 if not {'behavior_source','behavior_csv_row'}.issubset(df):
  raise ValueError('Source enrichment requires behavior_source and behavior_csv_row')
 df=df.copy()
 if a.poll_column not in df:df[a.poll_column]=np.nan
 for path,ids in df.groupby('behavior_source',dropna=False).groups.items():
  if not isinstance(path,str) or not Path(path).is_file():
   print('WARN missing behavior source',path,flush=True);continue
  src=pd.read_csv(path,low_memory=False)
  if a.poll_column not in src:
   print('WARN missing poll column',path,flush=True);continue
  rows=pd.to_numeric(df.loc[ids,'behavior_csv_row'],errors='coerce')
  good=rows.notna()&(rows>=0)&(rows<len(src))&(rows%1==0)
  ix=np.asarray(list(ids))[good.to_numpy()]
  if len(ix):
   df.loc[ix,a.poll_column]=pd.to_numeric(src.iloc[rows[good].astype(int).to_numpy()][a.poll_column],errors='coerce').to_numpy()
 print('POLL enrichment nonmissing:',int(df[a.poll_column].notna().sum()),'/',len(df),flush=True)
 return df

def history(g,a):
 if a.history_source=='column':
  if a.history_column not in g:raise ValueError('Missing history column')
  return pd.to_numeric(g[a.history_column],errors='coerce').to_numpy(float)
 # Recover a valid run after a known reward even if earlier trials are missing.
 # Unknown history is NEVER silently reset to zero after a gap.
 h=np.full(len(g),np.nan)
 r=pd.to_numeric(g.reward,errors='coerce').to_numpy(float)
 t=pd.to_numeric(g[a.trial_column],errors='coerce').to_numpy(float)
 run=0.0 if len(t) and np.isfinite(t[0]) and t[0]<=1 else np.nan
 for i in range(len(g)):
  if i and not(np.isfinite(t[i]) and np.isfinite(t[i-1]) and t[i]==t[i-1]+1):
   run=np.nan
  h[i]=run
  if r[i]==1:run=0.0
  elif r[i]==0 and np.isfinite(run):run+=1
  else:run=np.nan
 return h

def source_history(df,a):
 # Compute history using full original behavioral source, then join back by
 # behavior_csv_row; crucial when neural trials are filtered or noncontiguous.
 if not {'behavior_source','behavior_csv_row'}.issubset(df):
  return np.full(len(df),np.nan),{'source_history_status':'source metadata unavailable'}
 result=pd.Series(np.nan,index=df.index,dtype=float)
 count=0;issues=[]
 for path,ids in df.groupby('behavior_source',dropna=False).groups.items():
  if not isinstance(path,str) or not Path(path).is_file():
   issues.append(f'missing source: {path}');continue
  src=pd.read_csv(path,low_memory=False)
  if 'reward' not in src:
   issues.append(f'no reward: {path}');continue
  # A source may contain multiple sessions/roles; use grouping when available.
  src=src.copy();src['_source_row']=np.arange(len(src))
  cols=[c for c in ['subject','session','session_id','role'] if c in src.columns]
  if a.trial_column in src.columns:
   order=a.trial_column
  elif 'trial_num' in src.columns:order='trial_num'
  elif 'trial' in src.columns:order='trial'
  else:order=None
  if order is None:
   issues.append(f'no trial column: {path}');continue
  vals=np.full(len(src),np.nan)
  groups=src.groupby(cols,dropna=False,sort=False) if cols else [(None,src)]
  for _,g in groups:
   g=g.sort_values(order,kind='stable')
   tmp=g.rename(columns={order:a.trial_column}) if order!=a.trial_column else g
   hh=history(tmp,a)
   vals[g._source_row.to_numpy(int)]=hh
  rows=pd.to_numeric(df.loc[ids,'behavior_csv_row'],errors='coerce')
  valid=rows.notna()&(rows>=0)&(rows<len(src))&(rows%1==0)
  selected=np.array(list(ids))[valid.to_numpy()]
  if len(selected):
   result.loc[selected]=vals[rows[valid].astype(int).to_numpy()]
   count+=len(selected)
 return result.to_numpy(float),{'source_history_mapped_rows':count,'source_history_issues':'; '.join(issues[:8])}

def win(arr,idx,window,a):
 t=a.start+np.arange(arr.shape[1])/a.fps;sel=(t>=window[0]-1e-8)&(t<window[1]-1e-8)
 if not sel.any():raise ValueError(f'Empty window {window}, observed {t[0]}..{t[-1]}')
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning)
  return np.nanmean(np.asarray(arr[idx][:,sel,:],float),axis=1)

def design(poll,h,reward):
 # 0 reference, bins 1,2,3,4+; outcome and evidence are jointly controlled.
 X=np.column_stack([poll,reward]+[(h==i).astype(float) for i in range(1,5)])
 return X

def cv_unique_r2(Y,X,folds,alpha,seed):
 # Held-out full-vs-reduced R2, each regressor block removed in turn.
 cv=KFold(n_splits=folds,shuffle=True,random_state=seed)
 sums=np.zeros((3,Y.shape[1]));den=np.zeros(Y.shape[1]);nvalid=np.zeros(Y.shape[1]);blocks=[list(range(1,X.shape[1])),[1]+list(range(2,X.shape[1])),[0,1]]
 for tr,te in cv.split(X):
  # train-only standardization; outcome/history dummies retain linear model interpretation
  mu=X[tr].mean(0);sd=X[tr].std(0);sd[sd<1e-10]=1
  xx=(X-mu)/sd
  ymu=np.nanmean(Y[tr],axis=0);ytr=np.where(np.isfinite(Y[tr]),Y[tr],ymu);yte=Y[te]
  good=np.isfinite(yte);den+=np.sum(np.where(good,(yte-ymu)**2,0),axis=0);nvalid+=good.sum(0)
  full=Ridge(alpha=alpha).fit(xx[tr],ytr).predict(xx[te]);loss=np.sum(np.where(good,(yte-full)**2,0),axis=0)
  sums[0]+=loss
  for k,cols in enumerate(blocks[1:],1):
   pred=Ridge(alpha=alpha).fit(xx[tr][:,cols],ytr).predict(xx[te][:,cols]);sums[k]+=np.sum(np.where(good,(yte-pred)**2,0),axis=0)
 # blocks[1] excludes poll; blocks[2] excludes history, so these are unique predictive contributions
 return dict(full_r2=np.nanmean(1-sums[0]/np.maximum(den,1e-12)),poll_unique_r2=np.nanmean((sums[1]-sums[0])/np.maximum(den,1e-12)),history_unique_r2=np.nanmean((sums[2]-sums[0])/np.maximum(den,1e-12)))

def covariance_metrics(x,y):
 # Outcome-conditional residuals; do not mix outcome-driven signal into noise covariance.
 z=np.vstack((x-x.mean(0),y-y.mean(0)))
 cov=LedoitWolf().fit(z).covariance_+np.eye(x.shape[1])*1e-8
 d=x.mean(0)-y.mean(0)
 full=float(d@np.linalg.solve(cov,d));diag=float(np.sum(d*d/np.diag(cov)))
 s=np.linalg.norm(d)
 aligned=float(d@cov@d/(s*s)) if s>1e-12 else np.nan
 frac=float(d@cov@d/(np.trace(cov)*s*s)) if s>1e-12 else np.nan
 if x.shape[1]>1:
  sd=np.std(z,axis=0,ddof=1);good=np.isfinite(sd)&(sd>1e-8)
  if good.sum()>=2:
   c=np.corrcoef(z[:,good],rowvar=False);ii=np.triu_indices(int(good.sum()),1);corr=float(np.nanmean(c[ii]))
  else:corr=np.nan
 else:corr=np.nan
 return cov,full,diag,corr,aligned,frac

def crossnobis(xtr,ytr,xte,yte):
 # Train covariance, independent test mean contrast. Symmetrized by caller.
 cov,*_=covariance_metrics(xtr,ytr)
 dt=xtr.mean(0)-ytr.mean(0);dv=xte.mean(0)-yte.mean(0)
 return float(dt@np.linalg.solve(cov,dv)),float(np.sum(dt*dv/np.diag(cov)))

def poll_bins(poll,a):
 # Three mutually exclusive bins: <9, 9-10 inclusive, >10 by default.
 return np.where(poll<a.poll_low,0,np.where(poll<=a.poll_high,1,2)).astype(int)

def conditional(X,rew,pbin,n,a,rng):
 # Fixed neuron subset across bins; balance outcomes separately within each bin.
 rows=[]
 for b in range(3):
  ids=np.flatnonzero(pbin==b);r=ids[rew[ids]==1];nr=ids[rew[ids]==0]
  if min(len(r),len(nr))<max(a.min_cell,a.folds*2):continue
  k=min(len(r),len(nr));r=rng.choice(r,k,replace=False);nr=rng.choice(nr,k,replace=False)
  ix=np.r_[r,nr];yy=np.r_[np.ones(k,int),np.zeros(k,int)]
  fold=StratifiedKFold(n_splits=a.folds,shuffle=True,random_state=int(rng.integers(2**31-1)))
  ds=[]
  for tr,te in fold.split(ix,yy):
   it=ix[tr];iv=ix[te];xt=X[it[rew[it]==1]];yt=X[it[rew[it]==0]];xv=X[iv[rew[iv]==1]];yv=X[iv[rew[iv]==0]]
   if min(len(xt),len(yt),len(xv),len(yv))<2:continue
   try:
    f,d=crossnobis(xt,yt,xv,yv);f2,d2=crossnobis(xv,yv,xt,yt)
    ds.append(((f+f2)/2,(d+d2)/2))
   except (np.linalg.LinAlgError,ValueError):continue
  if len(ds)!=a.folds:continue
  try:cov,_,_,corr,aligned,frac=covariance_metrics(X[r],X[nr])
  except (np.linalg.LinAlgError,ValueError):continue
  f,d=np.mean(ds,axis=0)
  rows.append(dict(poll_bin=b,n_neurons=n,n_reward=k,n_nonreward=k,cv_d2_full=f,cv_d2_diagonal=d,covariance_contribution=f-d,noise_corr_mean=corr,signal_aligned_noise=aligned,signal_aligned_noise_fraction=frac))
 return rows

def paired_tests(session):
 out=[]
 for (subject,comparison,n,metric),_ in []:pass
 for (subject,metric,n),g in session.groupby(['subject','metric','n_neurons']):
  wide=g.pivot_table(index=['session','poll_bin'],columns='role',values='value')
  if not {'actor','observer'}.issubset(wide):continue
  # Average paired difference per session BEFORE testing, not treating history bins as independent.
  delta=(wide.actor-wide.observer).dropna().groupby(level=0).mean()
  if len(delta)<5:continue
  try:p=float(wilcoxon(delta).pvalue) if np.any(delta!=0) else 1.
  except ValueError:p=np.nan
  out.append(dict(subject=subject,metric=metric,n_neurons=n,n_paired_sessions=len(delta),mean_actor_minus_observer=delta.mean(),wilcoxon_p=p))
 return pd.DataFrame(out)

def plot_all(group,out):
 if group.empty:return
 for metric in METRICS:
  dat=group[group.metric==metric]
  if dat.empty:continue
  fig,axs=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
  for ax,(subject,sub) in zip(axs,dat.groupby('subject')):
   for (role,n),s in sub.groupby(['role','n_neurons']):
    s=s.sort_values('poll_bin');ax.plot(s.history_bin,s.value,marker='o',label=f'{role} N={n}')
   ax.set_title(str(subject));ax.set_xlabel('Captured polls: 0 = <9, 1 = 9-10, 2 = >10');ax.set_xticks([0,1,2],['<9','9-10','>10']);ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2)
  axs[0].set_ylabel(metric);fig.suptitle(metric+' vs captured polls (session means)');fig.tight_layout();fig.savefig(out/f'{metric}_polls.png',dpi=180);plt.close(fig)

def main():
 a=cli();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(a.seed)
 tr=pd.read_csv(a.trials,low_memory=False).reset_index(drop=True);tr=enrich(tr,a)
 C=np.load(a.choice,mmap_mode='r');F=np.load(a.feedback,mmap_mode='r')
 if C.ndim!=3 or F.shape!=C.shape:raise ValueError(f'Expected equal (trials,time,neurons) arrays: {C.shape}, {F.shape}')
 req={'neural_index','session_id','subject','role','reward',a.trial_column,a.poll_column}
 if not req.issubset(tr):raise ValueError(f'Missing columns: {req-set(tr.columns)}')
 tr['role']=tr.role.astype(str).str.lower().str.strip().replace({'0':'actor','1':'observer'})
 tr['subject']=tr.subject.astype(str).str.strip();tr['session_id']=tr.session_id.astype(str)
 tr['neural_index']=pd.to_numeric(tr.neural_index,errors='raise').astype(int)
 if tr.neural_index.duplicated().any() or tr.neural_index.min()<0 or tr.neural_index.max()>=len(C):raise ValueError('Invalid neural_index mapping')
 tr['reward']=pd.to_numeric(tr.reward,errors='coerce');tr[a.poll_column]=pd.to_numeric(tr[a.poll_column],errors='coerce')
 # History calculated on COMPLETE chronological sequence before filtering for neural quality.
 tr=tr.sort_values(['subject','session_id','role',a.trial_column])
 if a.history_source=='compute':
  tr['_hist']=np.nan
  if a.source_enrichment:
   source_h,meta=source_history(tr,a)
   print('SOURCE HISTORY:',meta,flush=True)
   tr['_hist']=source_h
  for _,ids in tr.groupby(['subject','session_id','role'],sort=False).groups.items():
   local=history(tr.loc[ids],a)
   old=tr.loc[ids,'_hist'].to_numpy(float)
   tr.loc[ids,'_hist']=np.where(np.isfinite(old),old,local)
 else:tr['_hist']=pd.to_numeric(tr[a.history_column],errors='coerce')
 tr['_hist']=np.where(np.isfinite(tr._hist),np.minimum(tr._hist,a.history_max),np.nan)
 summary=[];enc=[];qc=[];counts=[]
 print('GLOBAL DATA QC: rows',len(tr),'poll finite',int(tr[a.poll_column].notna().sum()),'reward valid',int(tr.reward.isin([0,1]).sum()),'history finite',int(tr._hist.notna().sum()),flush=True)
 tr[['subject','session_id','role',a.trial_column,'reward',a.poll_column,'_hist']].head(30).to_csv(out/'diagnostic_sample.csv',index=False)
 for (subject,sid,role),g in tr.groupby(['subject','session_id','role']):
  if role not in ['actor','observer']:continue
  g=g.sort_values(a.trial_column);idx=g.neural_index.to_numpy()
  try:cp=win(C,idx,a.pre,a);cq=win(C,idx,a.post,a);fp=win(F,idx,a.pre,a);fq=win(F,idx,a.post,a)
  except ValueError as e:print('SKIP',subject,sid,role,e,flush=True);continue
  rew=g.reward.to_numpy(float);poll=g[a.poll_column].to_numpy(float);h=g._hist.to_numpy(float)
  pb=poll_bins(poll,a)
  for bb in range(3):
   for outcome in [0,1]:
    counts.append(dict(subject=subject,session=sid,role=role,poll_bin=bb,reward=outcome,n_trials=int(np.sum((pb==bb)&(rew==outcome)&np.isfinite(poll)))))
  ok=np.isfinite(rew)&np.isin(rew,[0,1])&np.isfinite(poll)&np.isfinite(h)
  valid=np.isfinite(cp)&np.isfinite(cq)&np.isfinite(fp)&np.isfinite(fq)
  neurons=np.flatnonzero((valid[ok].sum(0)>=a.min_neuron_trials)&(valid[ok].mean(0)>=a.min_valid_fraction)) if ok.any() else np.array([],int)
  qc.append(dict(subject=subject,session=sid,role=role,n_trials=len(g),n_reward_valid=int(np.isin(rew,[0,1]).sum()),n_poll_valid=int(np.isfinite(poll).sum()),n_history_valid=int(np.isfinite(h).sum()),n_behavior_valid=int(ok.sum()),n_neurons=len(neurons),n_trial_gaps=int(np.sum(np.diff(pd.to_numeric(g[a.trial_column],errors='coerce').to_numpy(float))!=1))))
  if len(neurons)<min(a.sizes):continue
  # Encoding: complete-case per neuron; train/test folds on trials, no imputation of outcome.
  for event,Y in [('choice_pre',cp),('choice_post',cq),('feedback_pre',fp),('feedback_post',fq)]:
   ids=np.flatnonzero(ok)
   if len(ids)<max(a.min_regression_trials,a.folds*5):continue
   designX=design(poll[ids],h[ids],rew[ids]);y=Y[ids][:,neurons]
   # Restrict to neurons with complete data for the current event to avoid train/test leakage.
   good=np.isfinite(y).all(0);y=y[:,good]
   if y.shape[1]<min(a.sizes):continue
   try:sc=cv_unique_r2(y,designX,a.folds,a.ridge,a.seed)
   except ValueError:continue
   enc.append(dict(subject=subject,session=sid,role=role,event=event,n_trials=len(ids),n_neurons=y.shape[1],**sc))
  # Conditional discriminability and noise structure on feedback post.
  for n in a.sizes:
   if n>len(neurons):continue
   for rep in range(a.repeats):
    subset=rng.choice(neurons,n,replace=False)
    use=ok&valid[:,subset].all(1)
    if use.sum()<a.min_regression_trials:continue
    rr=rew[use].astype(int);bb=pb[use];xx=fq[use][:,subset]
    for row in conditional(xx,rr,bb,n,a,rng):
     summary.append(dict(subject=subject,session=sid,role=role,repeat=rep,**row))
  print(f'{subject} {sid} {role}: {len(neurons)} neurons, {ok.sum()} trials',flush=True)
 pd.DataFrame(qc).to_csv(out/'qc.csv',index=False)
 pd.DataFrame(counts).to_csv(out/'poll_cell_counts.csv',index=False)
 pd.DataFrame(enc).to_csv(out/'encoding_unique_cv_r2.csv',index=False)
 raw=pd.DataFrame(summary);raw.to_csv(out/'subset_poll_metrics.csv',index=False)
 if raw.empty:print('No captured-polls cells met min-cell QC. Inspect qc.csv and poll_cell_counts.csv.',flush=True);return
 keys=['subject','session','role','poll_bin','n_neurons'];s=raw.groupby(keys,as_index=False)[METRICS].mean();s.to_csv(out/'session_poll_metrics.csv',index=False)
 long=s.melt(id_vars=keys,value_vars=METRICS,var_name='metric',value_name='value')
 # Retain matched Actor/Observer sessions, and require same session across history bins for each plotted point.
 matched=long.groupby(['subject','session','poll_bin','n_neurons','metric']).filter(lambda x:set(x.role)=={'actor','observer'})
 matched.to_csv(out/'paired_session_poll_metrics.csv',index=False)
 group=matched.groupby(['subject','role','poll_bin','n_neurons','metric'],as_index=False).agg(value=('value','mean'),n_sessions=('session','nunique'))
 group.to_csv(out/'paired_group_poll_metrics.csv',index=False)
 paired_tests(matched).to_csv(out/'paired_role_poll_tests.csv',index=False)
 plot_all(group,out)
 if enc:
  e=pd.DataFrame(enc);agg=e.groupby(['subject','role','event'],as_index=False)[['full_r2','poll_unique_r2','history_unique_r2']].mean();agg.to_csv(out/'encoding_group_summary.csv',index=False)
  for metric in ['poll_unique_r2','history_unique_r2']:
   fig,ax=plt.subplots(figsize=(9,4));labels=[];vals=[]
   for _,r in agg.iterrows():labels.append(f'{r.subject}\n{r.role}\n{r.event}');vals.append(r[metric])
   ax.bar(range(len(vals)),vals);ax.set_xticks(range(len(vals)),labels,rotation=75,ha='right',fontsize=7);ax.set_ylabel('Held-out unique R²');ax.set_title(metric);fig.tight_layout();fig.savefig(out/f'{metric}_encoding.png',dpi=180);plt.close(fig)
 print('Wrote results to',out,flush=True)
if __name__=='__main__':main()
