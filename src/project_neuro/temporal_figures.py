"""Presentation figures for independent session fits and within-session uncertainty."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .temporal_inputs import OUT, PILOTS
from .temporal_tdr import START, STOP, MIN_SUCCESS

COLORS=['#006c75','#a94c24','#5e4885']
LINKS=['pairwise_angles','delta_timecourse','se_stability','delta_heatmap','animal_timecourses','early_late']
WINDOW_LABELS=[f'{lo:g}–{hi:g}' for lo,hi in zip(START,STOP)]


def save(fig,name,stage='postfeedback'):
    path=OUT/'figures'/stage
    path.mkdir(parents=True,exist_ok=True)
    fig.savefig(path/(name+'.png'),dpi=320,bbox_inches='tight')
    fig.savefig(path/(name+'.svg'),bbox_inches='tight',metadata={'Date':None})
    plt.close(fig)


def ticks(ax):
    ax.set_xticks(np.arange(0,9,2),[WINDOW_LABELS[i] for i in range(0,9,2)])
    ax.set_xlabel('Window after feedback (s)')


def pilot_plots(a,s,r):
    names={'actor_observer':'Actor / observer','actor_se':'Actor / SE','observer_se':'Observer / SE'}
    for kind,title in [(0,'Pairwise angles of independently refitted directions'),(1,'Relative alignment of the outcome directions with SE'),
                       (2,'SE similarity to the initial feedback direction')]:
        fig,axes=plt.subplots(2,2,figsize=(12,7.5),sharex=True,layout='constrained')
        for ax,key in zip(axes.flat,PILOTS):
            g=a[a.session==key].sort_values('window')
            t=s[s.session==key].sort_values('window')
            supp=r[r.session==key].pivot(index='window',columns='axis',values='supported')
            if kind==0:
                for k,(field,text) in enumerate(names.items()):
                    use=supp.iloc[:,0].copy()
                    relevant=[['actor_outcome','observer_outcome'],['actor_outcome','switch_evidence'],
                              ['observer_outcome','switch_evidence']][k]
                    use=supp[relevant].all(axis=1).reindex(g.window).to_numpy() & (g.valid_draws>=MIN_SUCCESS)
                    ax.plot(g.window,g[field],color=COLORS[k],lw=1.7,label=text)
                    ax.scatter(g.window,g[field],s=27,edgecolors=COLORS[k],facecolors=np.where(use,COLORS[k],'white'),zorder=3)
                ax.set(ylim=(0,180),ylabel='Angle (degrees)')
            elif kind==1:
                ax.fill_between(g.window,g.delta_low,g.delta_high,alpha=.17,color=COLORS[0])
                ax.plot(g.window,g.delta,color=COLORS[0])
                ax.scatter(g.window,g.delta,edgecolors=COLORS[0],facecolors=np.where(g.all_directions_supported,COLORS[0],'white'),zorder=3)
                ax.axhline(0,lw=.8,color='.5',ls=':')
                ax.set_ylabel('Observer–SE minus actor–SE (°)')
            else:
                ax.fill_between(t.window,t.cos_low,t.cos_high,alpha=.17,color=COLORS[2])
                ax.plot(t.window,t.cosine,color=COLORS[2])
                use=t.se_supported.to_numpy() & bool(t.loc[t.window==0,'se_supported'].item()) & (t.valid_draws>=MIN_SUCCESS)
                ax.scatter(t.window,t.cosine,edgecolors=COLORS[2],facecolors=np.where(use,COLORS[2],'white'),zorder=3)
                ax.axhline(0,lw=.8,color='.5',ls=':')
                ax.set(ylim=(-1.05,1.1),ylabel='Signed cosine with initial SE')
            ax.set_title(f"{key.replace('sub-','').replace('_ses-',' · ')}   |   {g.n_units.iloc[0]} units, {g.n_trials.iloc[0]} trials",fontsize=11)
            ticks(ax)
            ax.grid(axis='y',alpha=.16)
        if kind==0:
            axes[0,0].legend(fontsize=8,ncol=3,loc='lower left')
        subtitle='Solid markers meet held-out support and bootstrap criteria'
        if kind:
            subtitle+='  ·  shading gives within-session pointwise 95% intervals'
        fig.suptitle(title+'\n'+subtitle,fontsize=14)
        save(fig,LINKS[kind])


def cohort_plots(a,e,early,all_keys,summary):
    fig,axes=plt.subplots(1,2,figsize=(12,9),layout='constrained')
    lim=np.ceil(abs(a.delta).max()/10)*10
    for ax,sub in zip(axes,['Lalo','Offenbach']):
        keys=[key for key in all_keys if f'sub-{sub}_' in key]
        g=a[a.subject==sub]
        grid=g.pivot(index='session',columns='window',values='delta').reindex(keys)
        im=ax.imshow(np.ma.masked_invalid(grid),aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
        ax.set_facecolor('#d7d7d7')
        for i,key in enumerate(keys):
            good=g[(g.session==key)&g.all_directions_supported]
            ax.scatter(good.window,np.full(len(good),i),s=10,c='black')
        ax.set_yticks(np.arange(len(keys)),[k[-8:] for k in keys],fontsize=8)
        ax.set_title(f'{sub} · {len(keys)} recordings')
        ticks(ax)
    fig.colorbar(im,ax=axes,label='Δ angle (degrees)',shrink=.65)
    fig.suptitle('Outcome alignment by recording\nGray = excluded window   ·   dot = all three directions supported',fontsize=15)
    save(fig,LINKS[3])
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained',sharey=True)
    for ax,(sub,g) in zip(axes,summary.groupby('subject')):
        ax.fill_between(g.window,g.delta_q25,g.delta_q75,color=COLORS[0],alpha=.18)
        ax.plot(g.window,g.delta,marker='o',color=COLORS[0])
        ax.axhline(0,color='.4',ls=':')
        ticks(ax)
        ax.set_title(f'{sub} · {g.sessions.iloc[0]} complete recordings')
        ax.set_ylabel('Within-animal median Δ angle (°)')
    fig.suptitle('Time course on the same recordings at every window\nShading spans the 25th–75th session percentiles',fontsize=15)
    save(fig,LINKS[4])
    fig,axes=plt.subplots(1,2,figsize=(13,9),layout='constrained',sharex=True)
    for ax,sub in zip(axes,['Lalo','Offenbach']):
        g=early[(early.subject==sub)&(early.population=='good_mua')].sort_values('session')
        good=early[(early.subject==sub)&(early.population=='good')].set_index('session')
        y=np.arange(len(g))
        ax.hlines(y,g.low,g.high,color='#7c9098')
        ax.scatter(g.late_minus_early,y,s=26,facecolors=np.where(g.early_late_supported,COLORS[0],'white'),
                   edgecolors=COLORS[0],zorder=3)
        ax.scatter(g.tokens_duration,y+.18,marker='x',color=COLORS[1],s=21)
        ax.scatter(good.late_minus_early.reindex(g.session),y-.18,marker='+',color=COLORS[2],s=29)
        ax.set_yticks(y,g.session.str[-8:],fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0,color='.4',ls=':')
        ax.set(xlabel='Δ angle at 2.4–3.0 s minus Δ angle at 0–0.6 s (°)',title=f'{sub} · {len(g)} paired recordings')
    fig.suptitle('Early-to-late change within each recording\nCircle and line = good + MUA and paired 95% interval   ·   × = tokens/duration adjusted   ·   + = good only',fontsize=14)
    save(fig,LINKS[5])


def prechoice_plot(p,projections):
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    for i,(sub,g) in enumerate(p.groupby('subject')):
        for key,v in g.groupby('session'):
            axes[0].plot(v.start_s+.3,v.previous_actor_observer_angle,color=COLORS[i],alpha=.4,lw=1)
        gmed=g.groupby('start_s').previous_actor_observer_angle.median()
        axes[0].plot(gmed.index+.3,gmed,marker='o',lw=2.6,color=COLORS[i],label=f'{sub} (n={g.session.nunique()})')
    axes[0].set(xticks=[-.9,-.6],xticklabels=['−1.2 to −0.6','−0.9 to −0.3'],ylabel='Previous actor / observer outcome angle (°)',
                xlabel='Window before choice contact (s)',title='Prior-trial outcome encoding',ylim=(0,180))
    axes[0].legend()
    for i,sub in enumerate(['Lalo','Offenbach']):
        g=projections[(projections.subject==sub)&(projections.window==1)]
        for j,role in enumerate([1,0]):
            vals=g[g.previous_actor==role].omission_slope
            x=i*3+j
            axes[1].scatter(x+np.linspace(-.1,.1,len(vals)),vals,s=19,color=COLORS[i],alpha=.7)
            if len(vals):
                axes[1].hlines(vals.median(),x-.23,x+.23,color='black')
    axes[1].axhline(0,color='.4',ls=':')
    axes[1].set(xticks=[0,1,3,4],xticklabels=['Lalo\nactor','Lalo\nobserver','Offenbach\nactor','Offenbach\nobserver'],
                ylabel='Prior omission coefficient in SE projection',title='Held-out projection · −0.9 to −0.3 s')
    fig.suptitle('Pre-choice encoding of completed trial history',fontsize=16)
    save(fig,'previous_outcome','prechoice')
