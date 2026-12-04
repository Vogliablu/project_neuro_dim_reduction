"""Fit each recording, recording both failures and conditional uncertainty."""
import json
import numpy as np
import pandas as pd

from .dpca_validation import trial_splits
from .temporal_inputs import OUT, RELEASE, PILOTS
from .temporal_tdr import (AXES, START, STOP, METRICS, SEED, DRAWS, MIN_SUCCESS, normalized_fit,
                           episode_weights, bootstrap_axes, geometry, interval, designs, validation_folds)
from .tdr import fit_tdr


def verify_saved_reference(key, population):
    """Compare the actual archived temporal baseline to the previous released model."""
    dest=OUT/'sessions'/key
    with np.load(dest/f'{population}_models.npz') as new, np.load(RELEASE/'tdr'/key/population/'model.npz') as old:
        np.testing.assert_array_equal(new['unit_ids'],old['units'])
        matched=np.array_equal(new['rows'],old['rows'])
        if not matched:
            return dict(temporal_rows_match=False,temporal_axis_error=np.nan,temporal_angle_error_deg=np.nan)
        axes=new['axes'][0]
        np.testing.assert_allclose(axes,old['axes'],rtol=0,atol=1e-10)
        arc=float(np.max(np.abs(geometry(axes)-geometry(old['axes']))))
        assert arc<1e-8
        return dict(temporal_rows_match=True,temporal_axis_error=np.max(np.abs(axes-old['axes'])),
                    temporal_angle_error_deg=arc)


def estimate(key):
    dest=OUT/'sessions'/key
    behavior=pd.read_csv(RELEASE/'validation'/key/'behavior.csv.gz')
    units=pd.read_csv(dest/'units.csv')
    ledgers,angles,reliability,stability,contrasts,replications=[],[],[],[],[],[]
    with np.load(dest/'responses.npz') as data:
        for pop in ('good_mua','good'):
            columns=np.flatnonzero((units.quality=='good')|(pop=='good_mua'))
            ids=units.unit_id.to_numpy()[columns]
            original=data['rows']
            common=data['common']
            rows=original[common]
            b=behavior.iloc[rows]
            allcounts=data['counts'][:,:,columns]
            x=allcounts[common].astype(float)
            base=dict(session=key,subject=key.split('_')[0][4:],population=pop,n_units=len(ids),n_trials=len(rows))
            released=RELEASE/'tdr'/key/pop/'model.npz'
            if released.exists():
                with np.load(released) as ref:
                    np.testing.assert_array_equal(ref['rows'],original)
                    np.testing.assert_array_equal(ref['units'],ids)
                    match=fit_tdr(allcounts[:,0],behavior.iloc[original])
                    error=np.max(np.abs(match.axes-ref['axes']))
                    angle_error=np.max(np.abs(geometry(match.axes)-geometry(ref['axes'])))
                    np.testing.assert_allclose(match.axes,ref['axes'],atol=1e-10,rtol=0)
                    replications.append(dict(**base,released_trials=len(original),common_rows_dropped=len(original)-len(rows),
                                             max_axis_error=error,max_angle_error=angle_error))
            common_issue=''
            if not data['known']:
                common_issue='Unknown recording coverage'
            elif len(ids)<3:
                common_issue='Fewer than three selected units'
            elif b.groupby(['player','reward']).size().reindex(pd.MultiIndex.from_product([[0,1],[0,1]]),fill_value=0).min()<12:
                common_issue='Fewer than 12 trials in a role/outcome cell'
            else:
                try:
                    trial_splits(b[['player','reward']].to_numpy(),rows)
                except ValueError as exc:
                    common_issue=str(exc)
            if len(rows):
                stats={}
                for axis,keep,design,levels,minimum in designs(b):
                    stats[axis+'_rank']=np.linalg.matrix_rank(design) if len(design) else 0
                    stats[axis+'_cells']=json.dumps([int(((design[:,0]==a)&(design[:,1]==c)).sum())
                                                       for a in levels for c in (-1,1)])
            else:
                stats={a+'_rank':0 for a in AXES}
                stats.update({a+'_cells':json.dumps([0]*(6 if k==2 else 4)) for k,a in enumerate(AXES)})
            fits={}
            mu=x[:,0].mean(0) if len(x) else np.zeros(len(ids))
            sd=x[:,0].std(0) if len(x) else np.zeros(len(ids))
            for j,(lo,hi) in enumerate(zip(START,STOP)):
                issue=common_issue
                if not issue:
                    try:
                        model=normalized_fit(x[:,j],b,mu,sd)
                        if any(np.linalg.norm(r['coefficients'][:,0])/np.sqrt(len(ids))<=1e-8 for r in model.regressions.values()):
                            raise ValueError('Near-zero target coefficient')
                        fits[j]=model
                    except ValueError as exc:
                        issue=str(exc)
                ledgers.append(dict(**base,**stats,window=j,start_s=lo,stop_s=hi,
                                    physical_trials=data['support'][:,j].sum(),eligible=not issue,reason=issue))
            if not fits:
                continue
            weights=episode_weights(b)
            boot,fail=bootstrap_axes(x,b,weights)
            draws=geometry(boot)
            # Joint three-axis geometry follows the legacy all-regressions gate.
            draws[np.any(fail!=0,axis=2)]=np.nan
            folds=validation_folds(x,behavior,rows)
            folds.to_csv(dest/f'{pop}_folds.csv',index=False)
            se_boot=boot[:,:,:,2]
            cos=np.sum(se_boot*se_boot[:,0:1,:],axis=2).clip(-1,1)
            point=np.full((len(START),4),np.nan)
            vec=np.full((len(START),len(ids),3),np.nan)
            for j,m in fits.items():
                point[j]=geometry(m.axes)
                vec[j]=m.axes
            ids_complete=np.isfinite(draws[:,:,3]).all(1)
            band=np.nan
            if np.isfinite(point[:,3]).all() and ids_complete.sum()>=MIN_SUCCESS:
                band=np.quantile(np.max(abs(draws[ids_complete,:,3]-point[None,:,3]),axis=1),.95)
            full_support={}
            for j,m in fits.items():
                kbase=dict(**base,window=j,start_s=START[j],stop_s=STOP[j],center_s=(START[j]+STOP[j])/2)
                nvalid=int(np.isfinite(draws[:,j,3]).sum())
                record=dict(**kbase,attempted=DRAWS,valid_draws=nvalid,bootstrap_trials=int((b.switch_endpoint>=0).sum()),
                            simultaneous_delta_radius=band,complete_draws=ids_complete.sum())
                ok=[]
                for k,axis in enumerate(AXES):
                    f=folds[(folds.window==j)&(folds.axis==axis)&(folds.status=='ok')]
                    gain=1-f.full_sse.sum()/f.reduced_sse.sum() if len(f) and f.reduced_sse.sum()>0 else np.nan
                    supported=len(f)>=3 and gain>0 and (f.target_gain>0).sum()>len(f)/2
                    ok.append(supported)
                    valid_axis=boot[fail[:,j,k]==0,j,:,k]
                    disagreement=np.degrees(np.arccos(np.clip(valid_axis@m.axes[:,k],-1,1)))
                    reliability.append(dict(**kbase,axis=axis,
                                            bootstrap_orientation_median_deg=np.median(disagreement) if len(disagreement) else np.nan,
                                            bootstrap_orientation_p95_deg=np.quantile(disagreement,.95) if len(disagreement) else np.nan,
                                            bootstrap_fraction_opposite_hemisphere=(disagreement>90).mean() if len(disagreement) else np.nan,
                                            folds=len(f),positive_folds=(f.target_gain>0).sum() if len(f) else 0,
                                            heldout_partial_r2=gain,coefficient_rms=np.sqrt(np.mean(m.regressions[axis]['coefficients'][:,0]**2)),
                                            supported=supported,valid_draws=np.sum(fail[:,j,k]==0)))
                full_support[j]=all(ok) and nvalid>=MIN_SUCCESS
                for k,name in enumerate(METRICS):
                    record[name]=point[j,k]
                    record[name+'_low'],record[name+'_high']=interval(draws[:,j,k])
                angles.append(dict(**record,all_directions_supported=full_support[j]))
                if 0 in fits:
                    f=folds[(folds.window==j)&(folds.axis==AXES[2])&(folds.status=='ok')]
                    c=float(np.clip(m.axes[:,2] @ fits[0].axes[:,2],-1,1))
                    cl,ch=interval(cos[:,j])
                    stability.append(dict(**kbase,cosine=c,degrees=np.degrees(np.arccos(c)),cos_low=cl,cos_high=ch,
                                          valid_draws=np.isfinite(cos[:,j]).sum(),se_supported=ok[2],
                                          fixed_axis_heldout_slope_median=f.heldout_fixed_se_slope.median() if len(f) else np.nan,
                                          fixed_axis_test_folds=f.heldout_fixed_se_slope.count() if len(f) else 0))
            if 0 in fits and 8 in fits:
                differences=draws[:,8,3]-draws[:,0,3]
                lo,hi=interval(differences)
                rec=dict(**base,late_minus_early=point[8,3]-point[0,3],low=lo,high=hi,
                         valid_draws=np.isfinite(differences).sum(),early_late_supported=full_support[0] and full_support[8])
                for label,opts in [('tokens_duration',dict(nuisance=('captured_tokens','trial_duration'))),
                                   ('unit_count_metric',{})]:
                    metric=np.ones_like(sd) if label=='unit_count_metric' else sd
                    try:
                        adjusted=[geometry(normalized_fit(x[:,j],b,mu,metric,**opts).axes)[3] for j in (0,8)]
                        rec[label]=adjusted[1]-adjusted[0]
                    except ValueError as exc:
                        rec[label+'_reason']=str(exc)
                contrasts.append(rec)
            np.savez_compressed(dest/f'{pop}_models.npz',rows=rows,unit_ids=ids,mean=mu,scale=sd,axes=vec,
                                bootstrap_geometry=draws,bootstrap_se_cos=cos,bootstrap_failure=fail)
            if key in PILOTS:
                # Independently compare a literal resample with the fast multiplicity-weighted solver.
                for j in fits:
                    valid=np.flatnonzero((fail[:,j]==0).all(1))
                    if len(valid):
                        draw=valid[0]
                        ix=np.repeat(np.arange(len(b)),weights[draw].astype(int))
                        ref=normalized_fit(x[ix,j],b.iloc[ix],x[ix,0].mean(0),x[ix,0].std(0))
                        np.testing.assert_allclose(ref.axes,boot[draw,j],rtol=0,atol=1e-8)
    for name,records in [('eligibility',ledgers),('angles',angles),('reliability',reliability),('stability',stability),
                         ('early_late',contrasts),('replication',replications)]:
        pd.DataFrame(records).to_csv(dest/(name+'.csv'),index=False)
    return key
