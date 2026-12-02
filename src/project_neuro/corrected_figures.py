"""Presentation figures from verified session-level estimates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc
import numpy as np
import pandas as pd
from .tdr import vector_angle
from .corrected_audit import OUT

COLORS = ['#166886','#ae561b']
POP = 'good_mua'
EXAMPLE = 'sub-Lalo_ses-20230120'
CONDS = [(r,o) for r in range(2) for o in range(2)]


def save(fig, folder, name):
    for extension in ('png','svg'):
        fig.savefig(OUT/folder/f'{name}.{extension}',dpi=320,bbox_inches='tight',
                    metadata={'Date': None} if extension == 'svg' else {})
    plt.close(fig)


def label(r,o):
    return ('Observer' if r else 'Actor') + (' · omission' if o else ' · reward')


def legend(fig):
    handles = [Line2D([],[],color=COLORS[r],ls='--' if o else '-',marker='o' if not r else 's',
                      label=label(r,o)) for r,o in CONDS]
    fig.legend(handles=handles, loc='lower center',ncol=4,frameon=False)


def trajectories():
    fig, axes = plt.subplots(2,2,figsize=(11,8))
    for i,animal in enumerate(['Lalo','Offenbach']):
        folder = OUT/'pca'/f'sub-{animal}_ses-20230120'/POP
        m = np.load(folder/'model.npz')
        bounds = m['trajectories'][...,:2].reshape(-1,2)
        for j,(event,sl) in enumerate([('Navigation',slice(0,5)),('Feedback',slice(5,11))]):
            ax = axes[i,j]
            for r,o in CONDS:
                xy = m['trajectories'][r,o,sl,:2]
                ax.plot(*xy.T,color=COLORS[r],ls='--' if o else '-',alpha=.95)
                ax.scatter(*xy[0],s=55,marker='o' if not r else 's',facecolors='white',edgecolors=COLORS[r],zorder=3)
                ax.annotate('',xy[-1],xy[-2],arrowprops=dict(arrowstyle='-|>',color=COLORS[r],mutation_scale=15))
            ax.set(xlabel='PC1 score',ylabel='PC2 score',title=f'{animal}  ·  {event}  ·  50–{450 if j == 0 else 550} ms')
            for k,axis in enumerate(['x','y']):
                lo,hi = bounds[:,k].min(),bounds[:,k].max()
                getattr(ax,'set_'+axis+'lim')(lo-.12*(hi-lo),hi+.12*(hi-lo))
            ax.set_aspect('equal',adjustable='box')
    fig.suptitle('Population trajectories on January 20',fontsize=19)
    fig.text(.5,.92,'One shared basis per recording  ·  good + MUA  ·  open marker at the first bin center',ha='center')
    fig.subplots_adjust(top=.84,bottom=.13,hspace=.43,wspace=.23)
    legend(fig)
    save(fig,'pca','january20_trajectories')


def demixed():
    folder=OUT/'dpca'/EXAMPLE/POP
    m=np.load(folder/'model.npz')
    v=pd.read_csv(folder/'variance.csv')
    fig,axes=plt.subplots(1,4,figsize=(15,4.9),gridspec_kw={'width_ratios':[1,1,1,1.35]})
    t=np.arange(50,600,100)
    for ax,name in zip(axes,['role','outcome','outcome_time']):
        for r,o in CONDS:
            ax.plot(t,m[name][0,r,o],color=COLORS[r],ls='--' if o else '-',marker='s' if r else 'o',ms=3)
        ax.set(title=name.replace('_',' × ').title(),xlabel='Time after feedback (ms)',ylabel='First dPC score')
    ax=axes[-1]
    y=np.arange(len(v)); a=v.target_variance_fraction*100
    ax.hlines(y,v.low*100,v.high*100,color='#7d8d98')
    ax.scatter(a,y,color=COLORS[0])
    ax.set(yticks=y,yticklabels=v.marginalization.str.replace('_',' × '),xlabel='Condition-mean variance (%)',title='Variance partition')
    ax.invert_yaxis()
    ax.yaxis.tick_right()
    fig.suptitle('Feedback dPCA  ·  Lalo, January 20',fontsize=18)
    fig.subplots_adjust(top=.79,bottom=.24,wspace=.65)
    legend(fig)
    save(fig,'dpca','january20_components')


def geometry():
    folder=OUT/'tdr'/EXAMPLE/POP
    m=np.load(folder/'model.npz')
    names=['Actor outcome','Observer outcome','Switch evidence']
    colors=['#923b45','#126283','#197254']
    fig,axes=plt.subplots(1,3,figsize=(12,4.6))
    for ax,(i,j) in zip(axes,[(0,1),(0,2),(1,2)]):
        degrees=vector_angle(m['display'][:,i],m['display'][:,j])
        theta=np.radians(degrees)
        for dest,col in [((1,0),colors[i]),((np.cos(theta),np.sin(theta)),colors[j])]:
            ax.annotate('',dest,(0,0),arrowprops=dict(arrowstyle='-|>',color=col,lw=3,mutation_scale=20))
        ax.add_patch(Arc((0,0),.85,.85,theta1=0,theta2=degrees,color='.4'))
        ax.text(.57*np.cos(theta/2),.57*np.sin(theta/2),f'{degrees:.1f}°',ha='left',va='center',fontsize=14)
        ax.set(title=f'{names[i]} / {names[j]}',aspect='equal',xlim=(-.12,1.15),ylim=(-.15,1.12))
        ax.axis('off')
    fig.suptitle('TDR directions  ·  Lalo, January 20',fontsize=18)
    fig.text(.5,.10,'Each panel uses the plane of its two axes. Rotation is arbitrary. Angles use the high-dimensional neural dot products.',ha='center')
    fig.text(.5,.04,'Actor outcome in red   ·   Observer outcome in blue   ·   Switch evidence in green',ha='center')
    fig.subplots_adjust(top=.79,bottom=.18)
    save(fig,'tdr','january20_geometry')


def multisession(angles, sensitivity, predictions):
    primary=angles[(angles.population==POP)&(angles.variant=='primary')]
    limits = (10*np.floor((primary.delta_ci_low.min()-5)/10),
              10*np.ceil((primary.delta_ci_high.max()+5)/10))
    fig,axes=plt.subplots(1,2,figsize=(12,9),layout='constrained')
    for ax,(name,g) in zip(axes,primary.groupby('subject')):
        g=g.sort_values('date')
        y=np.arange(len(g))
        ax.hlines(y,g.delta_ci_low,g.delta_ci_high,color='#7d929e',lw=1.4)
        ax.scatter(g.delta_degrees,y,facecolors=np.where(g.n_valid < 150, 'white', COLORS[0]),
                   edgecolors=COLORS[0],s=24,zorder=3)
        ax.axvline(0,color='.45',ls=':',lw=1)
        ax.set(yticks=y,yticklabels=pd.to_datetime(g.date.astype(str)).dt.strftime('%b %d'),
               title=f'{name}  ·  {len(g)} sessions',xlabel='Observer–SE minus actor–SE angle (°)',xlim=limits)
        ax.invert_yaxis()
        ax.tick_params(axis='y',labelsize=9)
    fig.suptitle('Within-session differences in TDR angles\nGood + MUA  ·  95% episode-bootstrap intervals  ·  open markers below 150 valid draws',fontsize=15)
    save(fig,'multisession','delta_by_recording')
    fig,axes=plt.subplots(1,3,figsize=(13,4.7),layout='constrained')
    grid=angles.pivot(index=['session','subject'],columns=['population','variant'],values='delta_degrees')
    single=sensitivity[sensitivity.population==POP].pivot(index=['session','subject'],columns='variant',values='delta_degrees')
    ref=grid[(POP,'primary')]
    for ax,series,title in [(axes[0],grid[('good','primary')],'Good-only units'),
                            (axes[1],grid[(POP,'tokens_duration_adjusted')],'Tokens + duration adjusted')]:
        for k,sub in enumerate(['Lalo','Offenbach']):
            x=ref.xs(sub,level='subject')
            y=series.xs(sub,level='subject').reindex(x.index)
            ax.scatter(x,y,s=24,color=COLORS[k],alpha=.8,label=sub)
        ax.axline((0,0),slope=1,color='.65',ls='--')
        ax.set(xlabel='Primary Δ angle (°)',ylabel='Sensitivity Δ angle (°)',title=title,aspect='equal')
        ax.legend(frameon=False,fontsize=8)
    for j,name in enumerate(['tokens_only','duration_only']):
        delta=(single[name]-ref).dropna()
        for k,sub in enumerate(['Lalo','Offenbach']):
            group=delta.xs(sub,level='subject')
            axes[2].scatter(j+(k-.5)*.10+np.linspace(-.035,.035,len(group)),group,
                            color=COLORS[k],s=15,alpha=.8)
    axes[2].axhline(0,color='.6',ls='--')
    axes[2].set(xticks=[0,1],xticklabels=['Tokens only','Duration only'],ylabel='Adjusted minus primary Δ angle (°)',title='Separate covariates')
    fig.suptitle('Sensitivity of the angular contrast',fontsize=17)
    save(fig,'multisession','sensitivity')
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained',sharex=True)
    for ax,(sub,g) in zip(axes,predictions[(predictions.population==POP)&(predictions.forecast_n>0)].groupby('subject')):
        g=g.sort_values('date')
        y=np.arange(len(g))
        ax.hlines(y,g.auc_low,g.auc_high,color='#7d929e')
        ax.scatter(g.incremental_auc,y,s=23,color=COLORS[0])
        ax.axvline(0,color='.4',ls=':')
        ax.set(yticks=y,yticklabels=pd.to_datetime(g.date.astype(str)).dt.strftime('%b %d'),
               title=sub,xlabel='AUC(behavior + SE) − AUC(behavior)')
        ax.tick_params(axis='y',labelsize=7)
        ax.invert_yaxis()
    fig.suptitle('Next-choice forecasts after unrewarded trials\nEarlier-block training  ·  conditional trial-block intervals',fontsize=15)
    save(fig,'multisession','heldout_prediction')
