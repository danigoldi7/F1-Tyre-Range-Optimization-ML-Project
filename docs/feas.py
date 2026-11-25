import pandas as pd, numpy as np
D="nbtest/data/raw/"
laps=pd.read_parquet(D+"openf1_laps.parquet"); st=pd.read_parquet(D+"openf1_stints.parquet"); rc=pd.read_parquet(D+"openf1_race_control.parquet")
print(rc[rc.category.isin(["SafetyCar"])|rc.flag.isin(["RED","YELLOW","DOUBLE YELLOW"])][["lap_number","category","flag","message"]].head(10).to_string())
n0=len(laps)
m=laps.merge(st,on=["session_key","driver_number"])
m=m[(m.lap_number>=m.lap_start)&(m.lap_number<=m.lap_end)].copy()
m["tyre_age"]=m.tyre_age_at_start+(m.lap_number-m.lap_start)+1
last=st.groupby("driver_number").lap_end.max()
m["in_lap"]=(m.lap_number==m.lap_end)&(m.lap_end<m.driver_number.map(last))
sc_laps=set(rc[rc.category=="SafetyCar"].lap_number.dropna().astype(int))
keep=(m.lap_number>1)&(~m.is_pit_out_lap.fillna(False))&(~m.in_lap)&(~m.lap_number.isin(sc_laps))&m.lap_duration.notna()
c=m[keep].copy()
c=c[c.lap_duration<c.lap_duration.median()*1.07]
FUEL=0.055  # s per lap gained from fuel burn (assumption: ~1.7 kg/lap x ~0.03 s/kg)
c["fc"]=c.lap_duration+FUEL*c.lap_number
ref=c.sort_values("tyre_age").groupby(["driver_number","stint_number"])["fc"].transform(lambda s:s.iloc[:3].median())
c["deg"]=c["fc"]-ref
print(f"\nlaps {n0} -> clean {len(c)} ({len(c)/n0:.0%})")
for comp,g in c.groupby("compound"):
    if len(g)<30: print(comp,"too few laps",len(g)); continue
    slope=np.polyfit(g.tyre_age,g.deg,1)[0]
    print(f"{comp:6s} laps={len(g):4d}  wear slope={slope:.3f} s/lap  median loss by tyre age:",
          g.groupby(pd.cut(g.tyre_age,[0,5,10,15,20,25,30])).deg.median().round(2).tolist())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(7,4))
for comp,col in [("SOFT","#E10600"),("HARD","#555555")]:
    g=c[c.compound==comp].groupby("tyre_age").deg.median()
    ax.plot(g.index,g.values,"o-",color=col,label=comp.title(),ms=3)
ax.axhline(0,color="#aaa",lw=.8); ax.set_xlabel("Tyre age (laps)"); ax.set_ylabel("Time lost vs fresh tyres (s, fuel-corrected)")
ax.set_title("Bahrain 2023: the wear signal is visible"); ax.legend(frameon=False); ax.spines[["top","right"]].set_visible(False)
fig.tight_layout(); fig.savefig("feasibility_bahrain2023.png",dpi=150)
