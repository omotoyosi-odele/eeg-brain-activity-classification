"""Check the aggregate validation exports and rebuild all three figures."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent
data = root / 'validation'
models = ['kl', 'weighted_ce']
units = ['window', 'patient_balanced']
names = ['Unweighted KL', 'Weighted CE']
classes = ['Seizure', 'LPD', 'GPD', 'LRDA', 'GRDA', 'Other']
keys = [c.lower() for c in classes]
history, f1, matrices = {}, {}, {}
for model in models:
    h = pd.read_csv(data/f'{model}_history.csv').set_index('epoch')
    history[model] = h
    for unit in units:
        prefix = f'{model}_{unit}'
        report = pd.read_csv(data/f'{prefix}_report.csv',index_col=0)
        m = pd.read_csv(data/f'{prefix}_cm.csv',index_col=0).loc[keys,keys].to_numpy()
        stat = pd.read_csv(data/f'{prefix}_metrics.csv').iloc[0]
        assert stat.epoch == h.val_kl.idxmin() == 4
        assert np.isclose(m.sum(),10680 if unit=='window' else 194)
        support = m.sum(1)
        p = m.diagonal()/m.sum(0)
        r = m.diagonal()/support
        f = 2*p*r/(p+r)
        np.testing.assert_allclose(report.loc[keys],np.column_stack([p,r,f,support]))
        np.testing.assert_allclose(report.loc['macro avg'].iloc[:3],[p.mean(),r.mean(),f.mean()])
        np.testing.assert_allclose(report.loc['accuracy','precision'],m.trace()/m.sum())
        if unit=='window':
            assert np.isclose(h.loc[stat.epoch,'val_kl'],stat.KL)
            assert np.isclose(h.loc[stat.epoch,'val_macro_f1'],f.mean())
        f1[model,unit] = f
        matrices[model,unit] = m
        print(prefix,stat.KL, f.mean(), m.trace()/m.sum())
for unit in units:
    np.testing.assert_allclose(*(matrices[model,unit].sum(1) for model in models))

ink,muted = '#182D44','#40596B'
colors = ['#006C73','#BC4A1B']
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,
    'xtick.color':muted,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
def panels(title,subtitle,height=5.4):
    fig, axes = plt.subplots(1,2,figsize=(12,height))
    fig.subplots_adjust(left=.09,right=.965,bottom=.16,top=.74,wspace=.28)
    fig.text(.035,.91,title,size=19,weight='bold')
    fig.text(.035,.835,subtitle,color=muted,size=12)
    return fig,axes
def finish(name):
    fig.savefig(root/(name+'.png'),dpi=170)
    plt.close(fig)

fig,axes=panels('How much does patient weighting change class F1?',
    'Validation at epoch 4   /   10,680 windows from 194 patients',5.9)
for ax,u,title in zip(axes,units,['Equal weight per window','Equal total weight per patient']):
    y=np.arange(6)
    for i,m in enumerate(models):
        v=f1[m,u]
        bars=ax.barh(y+(i-.5)*.36,v,.32,color=colors[i],label=names[i])
        ax.bar_label(bars,fmt='%.3f',padding=4,fontsize=9)
    ax.set_yticks(y,classes)
    ax.set(xlim=(0,1),xticks=np.arange(0,1.1,.2),ylim=(5.6,-.6))
    ax.set_title(title,loc='left',weight='bold',pad=10)
    ax.set_axisbelow(True);ax.grid(axis='x',color='#E3E9ED')
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower center',frameon=False)
finish('class-f1')
fig,axes=panels('Both runs reached minimum validation KL at epoch 4',
    'The backbone was unfrozen at epoch 4 and AdamW restarted with a lower learning rate.')
for i,(m,h) in enumerate(history.items()):
    for ax,col in zip(axes,['val_kl','val_macro_f1']):
        ax.plot(h.index,h[col],color=colors[i],marker=['o','s'][i],lw=2,label=names[i])
for ax,title in zip(axes,['Validation KL   ↓','Validation macro F1   ↑']):
    ax.axvspan(3.5,4.5,color='#EAF0F3',zorder=-1)
    ax.set_title(title,loc='left',weight='bold',pad=10)
    ax.set_xticks(range(1,8),[f'E{i}' for i in range(1,8)])
    ax.grid(axis='y',color='#E3E9ED')
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower center',frameon=False)
finish('training')
fig,axes=panels('Where do validation errors go?',
    'Rows show consensus labels. Each cell gives the percentage predicted as the column class.',6.7)
for ax,m,title in zip(axes,models,names):
    cm=matrices[m,'window']
    pct=100*cm/cm.sum(1,keepdims=True)
    ax.imshow(pct,cmap='Blues',vmin=0,vmax=100)
    for a,b in np.ndindex(pct.shape):
        v=pct[a,b]
        ax.text(b,a,f'{v:.1f}',ha='center',va='center',color='white' if v>=56 else ink,
                weight='bold' if a==b else 'normal')
    ax.set_xticks(range(6),classes,rotation=30,ha='right')
    ax.set_yticks(range(6),classes)
    ax.set_title(title,weight='bold',loc='left',pad=10)
finish('confusion')
