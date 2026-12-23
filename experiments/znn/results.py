"""Build the matched comparison CSV files and the training curves from the downloaded run."""
from pathlib import Path
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
out=root/'results'
files={'bptt':out/'continuation/bptt' if (out/'continuation/bptt/test.json').exists() else out/'run/bptt',
       'hebb':out/'positive_retry/hebb','anti':out/'run/anti'}
names={'bptt':'BPTT','hebb':'Hebbian','anti':'Anti-Hebbian'}
colors={'bptt':'#057565','hebb':'#bd481c','anti':'#8553a7'}
metrics={}
trace=np.load(out/'final_traces.npz')
replay=json.loads((out/'cpu_check.json').read_text())+json.loads((out/'final_cpu_check.json').read_text())
table=[]; hist=[]; freq=[]; checks=[]
for m,folder in files.items():
    records=[json.loads(x) for x in (folder/'metrics.jsonl').read_text().splitlines()]
    assert records[-1]['step']==10000 and records[-1]['examples']==5120000
    assert [r['step'] for r in records]==[10,50]+list(range(100,10001,100))
    metrics[m]=records
    hist.extend(records)
    test=json.loads((folder/'test.json').read_text())
    s=test['test']
    assert test['selected']==min(records,key=lambda r:r['rmse'])['step']
    a=[r for r in replay if r['method']==m]
    assert test['steps']==10000 and test['examples']==5120000
    assert len(a)==6 and {(r['checkpoint'],r['condition']) for r in a}=={(c,n) for c in ('best','latest') for n in ('clean','training','evaluation')}
    assert all(r['step']==(test['selected'] if r['checkpoint']=='best' else 10000) for r in a)
    assert all(r['seed']==replay[0]['seed'] and r['repeats']==replay[0]['repeats'] for r in a)
    row={'method':names[m],'updates':test['steps'],'examples':test['examples'],'selected_update':test['selected'],
        'last_validation_rmse':records[-1]['rmse'],'test_rmse':s['rmse'],'test_continuation_rmse':s['continuation'],
        'test_unseen_rmse':s['heldout'],'test_late_std':s['late_std']}
    for r in a:
        key=r['checkpoint']+'_'+r['condition']
        checks.append({k:v for k,v in r.items() if k!='per_hz'})
        if r['condition']=='evaluation' or (r['condition']=='clean' and r['checkpoint']=='latest'):
            for k in ('full','continuation','heldout'):
                row[key+'_'+k]=r[k]
        for j,(hz,err) in enumerate(zip([2,3,4,5,6,7,8,2.5,3.5,4.5,5.5,6.5,7.5],r['per_hz'])):
            freq.append(dict(method=names[m],checkpoint=r['checkpoint'],update=r['step'],nominal_hz=hz,trained=j<7,condition=r['condition'],continuation_rmse=err))
    table.append(row)
    print(names[m],row)
for path,items in [('scores.csv',table),('curves.csv',hist),('per_frequency.csv',freq),('independent_tests.csv',checks)]:
    with open(out/path,'w',newline='') as f:
        cw=csv.DictWriter(f,fieldnames=list(items[0]))
        cw.writeheader();cw.writerows(items)
best=np.load(out/'traces.npz')
fig,axes=plt.subplots(3,1,figsize=(10.8,9),dpi=140)
fig.subplots_adjust(left=.082,right=.956,top=.847,bottom=.105,hspace=.58)
dark='#152e3a'
muted='#475e68'
fig.text(.038,.949,'Keeping the beat after the clicks stop',fontsize=19,weight='bold',color=dark)
fig.text(.038,.907,'5.12 million examples per method   /   Same 5 Hz test trial, with noise off   /   Shading marks the cue alone',size=10.5,color=muted)
ax,fx,bx=axes
end=1000+trace['onsets'][3]*1000
lo=min(-.09,min(np.min(t[m][:,3]) for t in [best,trace] for m in files)-.04)
hi=max(1.11,max(np.max(t[m][:,3]) for t in [best,trace] for m in files)+.04)
for a,t,title in [(ax,best,'Lowest validation error for each method'),(fx,trace,'Final weights after 10,000 updates')]:
    a.axvspan(end,2000,color='#eaf3f1')
    a.axvline(end,color='#769a95',lw=1,ls='--')
    for m in files:
        a.plot(t[m][:,3],color=colors[m],lw=2.2,label=names[m],ls='-' if m!='anti' else (0,(4,2)))
    a.plot(t['target'][:,3],color='#182a35',lw=1.5,ls=(0,(2,3)),label='Target',zorder=5)
    a.set(xlim=(0,2000),ylim=(lo,hi),yticks=[0,.5,1])
    a.set_xticks([0,500,1000,1500,2000],['0','0.5','1.0','1.5','2.0 s'])
    a.set_ylabel('Output',color=muted)
    a.set_title(title,loc='left',weight='bold',size=11.5,color=dark,pad=9)
ax.legend(loc='lower right',bbox_to_anchor=(1.02,1.025),ncol=4,borderpad=.1,frameon=False,fontsize=9,columnspacing=1.1)
for m,rs in metrics.items():
    x=np.array([v['examples'] for v in rs])/1e6
    y=np.array([v['continuation'] for v in rs])
    bx.plot(x,y,color=colors[m],lw=1.8,ls='-' if m!='anti' else (0,(4,2)))
bx.set(xlim=(0,5.12),ylim=(0,max(.5,max(v['continuation'] for v in hist)*1.06)))
bx.set_xticks([0,1,2,3,4,5.12])
bx.set_ylabel('RMSE',color=muted)
bx.set_xlabel('Training examples (millions)',color=muted)
bx.set_title('Validation error after the clicks stop',loc='left',weight='bold',color=dark,size=12,pad=7)
for a in axes:
    a.spines[:].set_visible(False)
    a.tick_params(length=0,pad=5,labelsize=9,colors=muted)
    a.grid(axis='y',lw=.7,color='#d6e1e4')
    a.set_axisbelow(True)
fig.text(.038,.02,'Lower error is better. The lower panel covers all seven trained tempos. The two local methods overlap for much of training.',color=muted,size=9.5)
fig.savefig(root/'Comparison.png',facecolor='white')

def web_traces(arrays):
    return {k:np.round(v[::2].T.astype(float),5).tolist() for k,v in arrays.items() if k!='onsets'}
assert np.array_equal(trace['onsets'],best['onsets']) and np.array_equal(trace['target'],best['target'])
payload=dict(ms=(trace['onsets']*1000).tolist(),latest=web_traces(trace),best=web_traces(best),scores=replay)
template=(root/'viewer.template.html').read_text()
(root/'Explore.html').write_text(template.replace('__DATA__',json.dumps(payload,separators=(',',':'),allow_nan=False)))

