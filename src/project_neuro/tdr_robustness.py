"""Geometry inference and forward cross-fitted switching readouts kept as separate estimands."""
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss

from .corrected_audit import ROOT,OUT as RELEASE
from .tdr import fit_tdr
from .tdr_behavior import phase_behavior,blocked_partitions
from .dpca_validation import block_bootstrap_indices
from .event_windows import check_split

OUT=ROOT/'results/presentation_final/tdr_robustness'
GRID=(.01,.1,1.,10.)
SEED=2026
FIELDS=['player','reward','choice_recorded','choice_actor','captured_tokens',
        'previous_reward','reward_two_back','previous_choice','original_order']


def behavioral_design(behavior):
    x=behavior[['player','reward','choice_recorded','choice_actor','captured_tokens','previous_reward']].copy()
    x['reward_two_back']=behavior.reward.shift(2)
    x['previous_choice']=behavior.choice_recorded.shift(1)
    x['original_order']=np.arange(len(behavior))/1000
    return x[FIELDS]


def forward_indices(rows,n_behavior):
    for fold,_,test,_,_ in blocked_partitions(rows,n_behavior):
        boundary=rows[test].min()-5
        train=np.flatnonzero(rows<boundary)
        yield fold,train,test,boundary


def independent_columns(x):
    """Retain a deterministic independent basis including an implicit intercept."""
    rank=1;keep=[]
    matrix=np.ones((len(x),1))
    for j in range(x.shape[1]):
        candidate=np.c_[matrix,x[:,j]]
        newrank=np.linalg.matrix_rank(candidate)
        if newrank>rank:
            keep.append(j);matrix=candidate;rank=newrank
    return np.asarray(keep,int)


def fit_readout(x,y,c):
    return make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=3000,solver='lbfgs')).fit(x,y)


def metrics(y,a,b):
    return dict(auc_a=roc_auc_score(y,a) if len(np.unique(y))==2 else np.nan,
                auc_b=roc_auc_score(y,b) if len(np.unique(y))==2 else np.nan,
                logloss_a=log_loss(y,a,labels=[0,1]),logloss_b=log_loss(y,b,labels=[0,1]),
                delta_auc=roc_auc_score(y,b)-roc_auc_score(y,a) if len(np.unique(y))==2 else np.nan,
                logloss_improvement=log_loss(y,a,labels=[0,1])-log_loss(y,b,labels=[0,1]),
                brier_a=brier_score_loss(y,a),brier_b=brier_score_loss(y,b))


def tune(x,y,rows):
    cutoff=np.sort(rows)[int(.7*len(rows))]
    tr=rows<cutoff-5;va=rows>=cutoff
    if tr.sum()<30 or va.sum()<10 or len(np.unique(y[tr]))<2:
        raise ValueError('Insufficient chronological tuning classes or rows')
    losses={}
    for c in GRID:
        model=fit_readout(x[tr],y[tr],c)
        losses[c]=log_loss(y[va],model.predict_proba(x[va])[:,1],labels=[0,1])
    return min(GRID,key=lambda c:(losses[c],c)),losses


def load_recording(key):
    base=RELEASE/'validation'/key
    b=pd.read_csv(base/'behavior.csv.gz')
    with np.load(base/'features.npz') as f:
        rows=f['feedback_rows']
        units=pd.read_csv(base/'units.csv')
        # Primary is all source good + MUA units; activity masks remain mandatory.
        keep=f['feedback_valid'].all(1)
        rows=rows[keep];counts=f['tdr_counts'][keep]
    with np.load(RELEASE/'tdr'/key/'good_mua/model.npz') as original:
        np.testing.assert_array_equal(rows,original['rows'])
        np.testing.assert_array_equal(units.unit_id,original['units'])
    np.testing.assert_allclose(b.previous_reward,b.reward.shift(1),equal_nan=True)
    expected=(b.choice_recorded.shift(-1)!=b.choice_actor).astype(float)
    expected.iloc[-1]=np.nan
    np.testing.assert_allclose(expected,b.switch_next,equal_nan=True)
    return b,rows,counts


def run_recording(key):
    dest=OUT/'sessions'/key;dest.mkdir(parents=True,exist_ok=True)
    b,rows,counts=load_recording(key)
    design=behavioral_design(b)
    available=b.forecast_eligible.to_numpy() & np.isfinite(design).all(1).to_numpy()
    folds=[];predictions=[];coefficients=[];sensitivities=[]
    last_fit=None
    for fold,tr,test,boundary in forward_indices(rows,len(b)):
        rec=dict(session=key,fold=fold,train_before_row=int(boundary),first_test_row=int(rows[test].min()))
        tr=tr[available[rows[tr]]]
        test=test[available[rows[test]] & b.switch_next.iloc[rows[test]].notna().to_numpy()]
        if not len(tr) or not len(test):
            folds.append(dict(**rec,status='no certified training/test rows'));continue
        # Generate historical out-of-fold neural predictors inside the outer training prefix.
        se=np.full(len(tr),np.nan);inner_records=[]
        for inner,itr,iva,inner_boundary in forward_indices(rows[tr],len(b)):
            if not len(itr):continue
            allowed=np.arange(len(b))<inner_boundary
            try:
                axis=fit_tdr(counts[tr[itr]],phase_behavior(b,allowed).iloc[rows[tr[itr]]])
                check_split(rows[tr[itr]],rows[tr[iva]],b.navigation_s.to_numpy(),b.feedback_s.to_numpy()+.6)
            except ValueError as exc:
                inner_records.append(str(exc));continue
            se[iva]=axis.project(counts[tr[iva]])[:,2]
        try:
            allowed=np.arange(len(b))<boundary
            outer_axis=fit_tdr(counts[tr],phase_behavior(b,allowed).iloc[rows[tr]])
            check_split(rows[tr],rows[test],b.navigation_s.to_numpy(),b.feedback_s.to_numpy()+.6)
            good=np.isfinite(se) & (rows[tr]+1<boundary)
            trainrows=rows[tr][good]
            x=design.iloc[trainrows].to_numpy()
            y=b.switch_next.iloc[trainrows].to_numpy(int)
            if len(y)<60 or min(np.bincount(y,minlength=2))<10:raise ValueError('Fewer than 60 cross-fitted rows or ten of either class')
            selected=independent_columns(x)
            x=x[:,selected];v=design.iloc[rows[test]].to_numpy()[:,selected]
            z=se[good];ztest=outer_axis.project(counts[test])[:,2]
            if z.std()<=1e-12:raise ValueError('Constant cross-fitted neural projection')
            interaction=all(((b.player.iloc[trainrows]==role)&(y==value)).sum()>=10 for role in [0,1] for value in [0,1])
            add=np.c_[z,(2*b.player.iloc[trainrows].to_numpy()-1)*z] if interaction else z[:,None]
            addtest=np.c_[ztest,(2*b.player.iloc[rows[test]].to_numpy()-1)*ztest] if interaction else ztest[:,None]
            xb=np.c_[x,add];vb=np.c_[v,addtest]
            if np.linalg.matrix_rank(np.c_[np.ones(len(xb)),xb])<xb.shape[1]+1:raise ValueError('Augmented design rank deficient')
            ca,la=tune(x,y,trainrows);cb,lb=tune(xb,y,trainrows)
            ma=fit_readout(x,y,ca);mb=fit_readout(xb,y,cb)
            ya=b.switch_next.iloc[rows[test]].to_numpy(int)
            pa=ma.predict_proba(v)[:,1];pb=mb.predict_proba(vb)[:,1]
            rec.update(status='complete',crossfit_rows=len(y),training_switches=int(y.sum()),test_rows=len(ya),
                       test_switches=int(ya.sum()),c_a=ca,c_b=cb,interaction=interaction,
                       retained_fields=' '.join(np.asarray(FIELDS)[selected]),rank_a=np.linalg.matrix_rank(np.c_[np.ones(len(x)),x]),
                       rank_b=np.linalg.matrix_rank(np.c_[np.ones(len(xb)),xb]),condition_number=np.linalg.cond(np.c_[np.ones(len(xb)),xb]))
            for i,row in enumerate(rows[test]):
                predictions.append(dict(session=key,fold=fold,row=int(row),player=int(b.player.iloc[row]),reward=int(b.reward.iloc[row]),
                                        truth=int(ya[i]),a=pa[i],b=pb[i],neural_projection=ztest[i]))
            for c in GRID:
                aa=fit_readout(x,y,c).predict_proba(v)[:,1];bb=fit_readout(xb,y,c).predict_proba(vb)[:,1]
                sensitivities.append(dict(session=key,fold=fold,c=c,**metrics(ya,aa,bb)))
            last_fit=(xb,y,trainrows,cb,len(selected),z.std(),interaction,fold)
        except ValueError as exc:
            rec['status']=str(exc);rec['inner_axis_issues']=' | '.join(sorted(set(inner_records)))
        folds.append(rec)
    pd.DataFrame(folds).to_csv(dest/'folds.csv',index=False)
    pd.DataFrame(predictions).to_csv(dest/'predictions.csv',index=False)
    pd.DataFrame(sensitivities).to_csv(dest/'regularization.csv',index=False)
    if not predictions:return dict(session=key,subject=key.split('_')[0][4:],eligible=False,reason='No outer fold passed; see sessions/<session>/folds.csv')
    p=pd.DataFrame(predictions)
    assert p.row.is_unique
    values=metrics(p.truth,p.a,p.b)
    draws=[];rng=np.random.default_rng(SEED)
    for j in range(200):
        ix=block_bootstrap_indices(p.row.to_numpy(),rng)
        sample=p.iloc[ix]
        draws.append(dict(draw=j,**metrics(sample.truth,sample.a,sample.b)))
    bootstrap=pd.DataFrame(draws);bootstrap.to_csv(dest/'paired_bootstrap.csv',index=False)
    for field in ['delta_auc','logloss_improvement']:
        values[field+'_low'],values[field+'_high']=bootstrap[field].quantile([.025,.975])
    # Conditional readout uncertainty in the last eligible outer-training fit.
    xb,y,trainingrows,c,nbase,zsd,interaction,fold=last_fit
    estimator=fit_readout(xb,y,c)
    for draw in range(-1,200):
        ix=np.arange(len(y)) if draw==-1 else block_bootstrap_indices(trainingrows,np.random.default_rng(SEED+draw))
        if len(np.unique(y[ix]))<2:continue
        model=estimator if draw==-1 else fit_readout(xb[ix],y[ix],c)
        raw=model[-1].coef_[0]/model[0].scale_
        coefficients.append(dict(draw=draw,fold=fold,se_coefficient=raw[nbase]*zsd,
                                 interaction_coefficient=raw[nbase+1]*zsd if interaction else np.nan,
                                 c=c,train_rows=len(y),units='Log odds per one training SD of SE',scope='Conditional on cross-fitted predictors and selected C'))
    pd.DataFrame(coefficients).to_csv(dest/'coefficients.csv',index=False)
    calibration=[]
    for tag in ['a','b']:
        assigned=pd.cut(p[tag],np.linspace(0,1,6),include_lowest=True)
        for group,g in p.groupby(assigned,observed=True):
            calibration.append(dict(model=tag,bin=str(group),n=len(g),mean_probability=g[tag].mean(),switch_fraction=g.truth.mean()))
    pd.DataFrame(calibration).to_csv(dest/'calibration.csv',index=False)
    return dict(session=key,subject=key.split('_')[0][4:],eligible=True,reason='',n_test=len(p),
                switches=int(p.truth.sum()),folds=p.fold.nunique(),**values)


def geometry_analysis():
    a=pd.read_csv(RELEASE/'multisession/session_angles.csv')
    primary=a.query("population=='good_mua' and variant=='primary'")
    adjusted=a.query("population=='good_mua' and variant=='tokens_duration_adjusted'")
    match=primary.merge(adjusted,on=['session','subject','population'],suffixes=('_primary','_adjusted'),validate='one_to_one')
    assert len(match)==43
    for row in match.itertuples():
        assert row.n_base_trials_primary==row.n_base_trials_adjusted
    match.to_csv(OUT/'geometry_matched.csv',index=False)
    a.to_csv(OUT/'geometry_all_populations.csv',index=False)
    summaries=[]
    for (sub,pop,var),g in a.groupby(['subject','population','variant']):
        value=g.delta_degrees.to_numpy();nonzero=value[value!=0]
        summaries.append(dict(subject=sub,population=pop,variant=var,n=len(g),positive=int((value>0).sum()),
            median=np.median(value),q25=np.quantile(value,.25),q75=np.quantile(value,.75),
            intervals_positive=int((g.delta_ci_low>0).sum()),intervals_negative=int((g.delta_ci_high<0).sum()),
            min_valid_bootstraps=g.n_valid.min(),directional_sign_p=binomtest(int((nonzero>0).sum()),len(nonzero),.5,alternative='greater').pvalue,
            inference='Exploratory one-sided sign test assumes independent exchangeable recordings within animal; no animal-population inference'))
    pd.DataFrame(summaries).to_csv(OUT/'geometry_summary.csv',index=False)
    return match
