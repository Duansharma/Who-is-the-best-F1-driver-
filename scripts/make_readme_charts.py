"""Build the PNG charts shown in the README into docs/images/.

Usage:  python3 scripts/make_readme_charts.py   (run scripts/run_ratings.py first)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
R=str(ROOT/"results")
OUT=ROOT/"docs"/"images"
TEXT,MUTED,GRID="#191919","#666666","#e6e6e6"
BLUE,ORANGE="#257de0","#f47230"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13,"axes.edgecolor":GRID,"axes.labelcolor":MUTED,
    "xtick.color":MUTED,"ytick.color":MUTED,"axes.spines.top":False,"axes.spines.right":False,"text.color":TEXT})

# 1. Calibration
cal=pd.read_csv(f"{R}/calibration.csv")
labels=["Champion\nteam","2nd","3rd","4th to 5th","6th to 8th","9th or\nlower"]
fig,ax=plt.subplots(figsize=(12,6.75),dpi=150)
x=range(len(cal)); w=0.38
b1=ax.bar([i-w/2-0.01 for i in x],cal.baseline,w,color=ORANGE,label="Original formula")
b2=ax.bar([i+w/2+0.01 for i in x],cal.improved,w,color=BLUE,label="Improved model")
for bars in (b1,b2):
    for b in bars: ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.01,f"{b.get_height():.2f}",ha="center",va="bottom",fontsize=11,color=TEXT)
ax.axhline(0.5,color=TEXT,lw=1.5,ls=(0,(4,3)))
ax.set_xticks(list(x)); ax.set_xticklabels(labels)
ax.set_ylim(0,0.8); ax.set_ylabel("Average driver rating"); ax.yaxis.grid(True,color=GRID); ax.set_axisbelow(True)
ax.set_xlabel("Where the team finished in the constructors' championship")
ax.legend(frameon=False,loc="upper left",ncol=2)
fig.suptitle("The original formula punished top cars and flattered the midfield",x=0.06,ha="left",fontsize=18,fontweight="bold")
ax.set_title("If 0.5 means \"as expected\", every bar should sit on the dashed line",loc="left",fontsize=12,color=MUTED)
fig.tight_layout(); fig.savefig(OUT/"calibration.png"); plt.close()

# 2. Top 10
c=pd.read_csv(f"{R}/improved/career_ratings.csv").head(10).iloc[::-1]
fig,ax=plt.subplots(figsize=(12,6.75),dpi=150)
y=list(range(len(c)))
bars=ax.barh(y,c.score-0.5,left=0.5,color=BLUE,height=0.62)
for i,(s,n) in enumerate(zip(c.score,c.seasons)):
    ax.text(s+0.002,i,f"{s:.3f}   {n} seasons",va="center",fontsize=11,color=TEXT)
ax.set_yticks(y); ax.set_yticklabels(c.name,color=TEXT)
ax.set_xlim(0.5,0.68); ax.xaxis.grid(True,color=GRID); ax.set_axisbelow(True)
ax.set_xlabel("Career score (0.5 = exactly what the car should do)")
fig.suptitle("The best F1 careers, 1950 to 2026, judged against their cars",x=0.06,ha="left",fontsize=18,fontweight="bold")
ax.set_title("Beat your car by a lot, every season, for many seasons",loc="left",fontsize=12,color=MUTED)
fig.tight_layout(); fig.savefig(OUT/"top10.png"); plt.close()

# 3. Formulas
fig=plt.figure(figsize=(12,6.75),dpi=150); fig.patch.set_facecolor("white")
fig.text(0.05,0.92,"The math",fontsize=22,fontweight="bold")
rows=[("1  Car strength",r"$K = 0.5\left(1-\frac{C-1}{N-1}\right) + 0.5\,\frac{T-T_{min}}{T_{max}-T_{min}}$","C = team's position, T = points (teammates only, one points system)"),
("2  Driver performance",r"$s = 0.85\,\frac{f-p}{f-1} + 0.15\,\frac{r-p}{r-1}$","p = finishing position, f = finishers, r = starters; crashes count as last"),
("3  Expected performance",r"$s_E = f(K)$   fitted from 77 seasons of data","what cars of strength K actually achieve"),
("4  Season rating",r"$D = F + (1-F)\,s^{\gamma}$,   $\gamma = \frac{\ln\left(\frac{0.5-F}{1-F}\right)}{\ln(s_E)}$","F = small floor for weak cars; s = s_E gives exactly 0.5; then 30% teammate head to head"),
("5  Career score",r"$\frac{\sum D + 3(0.5)}{n+3} - 0.5\,(\sigma - \bar{\sigma})$","rewards long careers and consistency; an average career stays at 0.5")]
yy=0.80
for t,f,note in rows:
    fig.text(0.05,yy,t,fontsize=14,fontweight="bold",color=BLUE,va="center")
    fig.text(0.33,yy,f,fontsize=17,va="center")
    fig.text(0.33,yy-0.065,note,fontsize=11,color=MUTED,va="center")
    yy-=0.155
fig.savefig(OUT/"formulas.png"); plt.close()
