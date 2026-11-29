from pathlib import Path
p=Path(__file__).resolve().parent/'build_publication_package.py'
s=p.read_text(encoding='utf-8')
a="    name=f'{num:02d}_{slug}'\n"
b="""    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    for ax in fig.axes:
        for scale,lim,axis in [(ax.get_xscale(),ax.get_xlim(),ax.xaxis),(ax.get_yscale(),ax.get_ylim(),ax.yaxis)]:
            if scale!='log':continue
            lo,hi=sorted(lim)
            ticks=[m*10.**k for k in range(int(np.floor(np.log10(lo)))-1,int(np.ceil(np.log10(hi)))+1) for m in [1,2,5] if lo<=m*10.**k<=hi]
            if len(ticks)>6:ticks=[x for x in ticks if abs(np.log10(x)-round(np.log10(x)))<1e-7]
            if len(ticks)>=2:
                axis.set_major_locator(FixedLocator(ticks))
                axis.set_major_formatter(FuncFormatter(lambda v,pos: f'{v:g}' if .001<=v<10000 else f'{v:.0e}'))
            axis.set_minor_formatter(NullFormatter())
    name=f'{num:02d}_{slug}'
"""
assert a in s;s=s.replace(a,b)
old="    ax.barh(yy,x,color=[green if k=='PROPOSED' else blue for k in primary],alpha=.82);ax.scatter(p90,yy,marker='|',s=95,color=orange,label='90th percentile',zorder=3);ax.set(xscale='log',xlabel='Energy-operator error (%)',title=short[s]);ax.invert_yaxis()"
new="""    for k,y,z,w in zip(primary,yy,x,p90):ax.plot([z,w],[y,y],color=green if k=='PROPOSED' else '#a6b5be',lw=2)
    ax.scatter(x,yy,c=[green if k=='PROPOSED' else blue for k in primary],s=43,label='Median',zorder=3);ax.scatter(p90,yy,marker='|',s=95,color=orange,label='90th percentile',zorder=3);ax.set(xscale='log',xlim=(.055,80),xlabel='Energy-operator error (%)',title=short[s])
"""
assert old in s;s=s.replace(old,new)
s=s.replace("axs[0].set_yticks(np.arange(len(primary)),[selected[k] for k in primary]);axs[1].legend(fontsize=8)","axs[0].set_yticks(np.arange(len(primary)),[selected[k] for k in primary]);axs[0].invert_yaxis();axs[1].legend(fontsize=8)")
p.write_text(s,encoding='utf-8')
