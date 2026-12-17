import numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.stats import norm, wilcoxon, t as student_t
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
FIG=OUT/'figures'; FIG.mkdir(exist_ok=True)

# Published benchmark ranges (Shavazipour et al., 2025)
LO=np.array([3.6,2.25,0.075,0.067,1.2,5.1],float)
HI=np.array([4.24,2.29,0.092,0.083,1.5,12.5],float)
BASE=np.array([4.07,2.27,0.08,0.075,1.39,8.21],float)
XREF=np.array([0.8725,0.9150],float)
BETA_SING=2.28
BETA_GUARD=5e-4  # numerical admissibility guard, not a physical threshold
EPS=1e-12


def objectives(theta):
    th=np.atleast_2d(theta)
    a,b,d,z,e,r=th.T
    x1,x2=XREF
    # Published benchmark equation, well-defined only away from beta=2.28.
    f1=a+(np.log((b/2-1.14)**2)+b**3)*x1
    gam=np.log(a/2-1)+a/2+1.5
    f2=gam+d*x1+z*x2+0.01/(e-x1*x1)+0.3/(e-x2*x2)
    f3=r-0.71/(1.09-x1*x1)
    f4=np.full_like(f1,-0.96+0.96/(1.09-x2*x2))
    return np.c_[f1,f2,f3,f4]

FBASE=objectives(BASE)[0]


def generate_independent(N, seed, guard=BETA_GUARD):
    rng=np.random.default_rng(seed)
    chunks=[]; n=0
    while n<N:
        m=max(1000,N-n+200)
        x=LO+rng.random((m,6))*(HI-LO)
        x=x[np.abs(x[:,1]-BETA_SING)>=guard]
        take=min(N-n,len(x)); chunks.append(x[:take]); n+=take
    return np.vstack(chunks)

RHO=np.eye(6)
for i,j,v in [(0,1,.35),(0,5,.25),(1,2,.35),(2,4,-.30),(3,4,.25)]:
    RHO[i,j]=RHO[j,i]=v
L=np.linalg.cholesky(RHO)

def generate_correlated(N, seed, guard=BETA_GUARD):
    rng=np.random.default_rng(seed)
    chunks=[]; n=0
    while n<N:
        m=max(1500,N-n+500)
        z=rng.standard_normal((m,6))@L.T
        u=norm.cdf(z)
        x=LO+u*(HI-LO)
        normed=(x-LO)/(HI-LO)
        ok=(np.abs(x[:,1]-BETA_SING)>=guard) & ~((normed[:,2]>.90)&(normed[:,4]<.10))
        x=x[ok]
        take=min(N-n,len(x)); chunks.append(x[:take]); n+=take
    return np.vstack(chunks)


def scaled_spaces(theta):
    inp=(theta-LO)/(HI-LO)
    F=objectives(theta)[:,:3]
    R=(F-FBASE[:3])/np.maximum(np.abs(FBASE[:3]),1e-12)
    denom=np.maximum(np.max(np.abs(R),axis=0),1e-12)
    impact=R/denom
    return inp,R,impact


def kpp_init(X,k,rng):
    n=len(X)
    idx=[int(rng.integers(n))]
    d2=((X-X[idx[0]])**2).sum(1)
    for _ in range(1,k):
        if d2.sum()<=0:
            cand=[i for i in range(n) if i not in idx]
            idx.append(cand[0]); continue
        probs=d2/d2.sum()
        j=int(rng.choice(n,p=probs))
        tries=0
        while j in idx and tries<10:
            j=int(rng.choice(n,p=probs)); tries+=1
        if j in idx:
            j=next(i for i in range(n) if i not in idx)
        idx.append(j)
        dnew=((X-X[j])**2).sum(1)
        d2=np.minimum(d2,dnew)
    return np.array(idx,dtype=int)


def approx_kmedoids(X,k,seed,candidate_cap=80,iters=6):
    n=len(X)
    if k<=0: return np.array([],dtype=int)
    if k>=n: return np.arange(n,dtype=int)
    rng=np.random.default_rng(seed)
    med=kpp_init(X,k,rng)
    for _ in range(iters):
        D=cdist(X,X[med])
        lab=D.argmin(1)
        new=[]
        for c in range(k):
            members=np.where(lab==c)[0]
            if len(members)==0:
                # farthest observation from all current medoids
                j=np.argmax(D.min(1)); new.append(int(j)); continue
            if len(members)>candidate_cap:
                cand=rng.choice(members,size=candidate_cap,replace=False)
            else: cand=members
            # choose candidate minimizing total distance to all members
            DD=cdist(X[cand],X[members])
            obj=DD.sum(1)
            best=cand[np.flatnonzero(obj==obj.min())].min()
            new.append(int(best))
        new=np.array(new,dtype=int)
        if np.array_equal(new,med): break
        med=new
    return med


def deterministic_two_medoids(X, global_ids, k=2, max_iters=100):
    """Deterministic k=1/2 medoids used in the primary six-class illustration.

    Initialization: first medoid is the observation farthest from the class centroid;
    second is farthest from the first. Updates are exact within each assigned cluster.
    Ties are broken by the smallest retained-scenario index.
    """
    n=len(X)
    if k<=0: return np.array([],dtype=int)
    if k>=n: return np.arange(n,dtype=int)
    centroid=X.mean(axis=0)
    d=np.linalg.norm(X-centroid,axis=1)
    cand=np.flatnonzero(np.isclose(d,d.max(),rtol=0,atol=1e-14))
    m1=cand[np.argmin(global_ids[cand])]
    med=[int(m1)]
    if k==2:
        d2=np.linalg.norm(X-X[m1],axis=1); d2[m1]=-1
        cand=np.flatnonzero(np.isclose(d2,d2.max(),rtol=0,atol=1e-14))
        m2=cand[np.argmin(global_ids[cand])]
        med.append(int(m2))
    med=np.array(med,dtype=int)
    for _ in range(max_iters):
        D=cdist(X,X[med]); labels=D.argmin(axis=1)
        new=[]
        for c in range(k):
            members=np.where(labels==c)[0]
            if len(members)==0:
                new.append(int(med[c])); continue
            DD=cdist(X[members],X[members]); obj=DD.sum(axis=1)
            cand_local=np.flatnonzero(np.isclose(obj,obj.min(),rtol=0,atol=1e-12))
            cand=members[cand_local]
            new.append(int(cand[np.argmin(global_ids[cand])]))
        new=np.array(new,dtype=int)
        if np.array_equal(new,med): break
        med=new
    return med

def tail_anchors(Z,impact,tau,seed):
    anchors=[]
    for i in range(impact.shape[1]):
        loq=np.quantile(impact[:,i],tau); hiq=np.quantile(impact[:,i],1-tau)
        for mask in [impact[:,i]<=loq, impact[:,i]>=hiq]:
            ids=np.where(mask)[0]
            local=approx_kmedoids(Z[ids],1,seed+1000*i+len(anchors),candidate_cap=100,iters=4)[0]
            anchors.append(int(ids[local]))
    # stable unique
    return np.array(list(dict.fromkeys(anchors)),dtype=int)


def fill_maximin(X, selected, B):
    sel=list(dict.fromkeys(map(int,selected)))
    while len(sel)<B:
        d=cdist(X,X[sel]).min(1)
        d[sel]=-1
        m=d.max(); cand=np.flatnonzero(np.isclose(d,m,rtol=0,atol=1e-14))
        sel.append(int(cand.min()))
    return np.array(sel[:B],dtype=int)


def select_method(theta,B,method,seed,lam=.5,tau=.05):
    inp,R,impact=scaled_spaces(theta)
    Z=np.c_[inp,lam*impact]
    if method=='Proposed':
        A=tail_anchors(Z,impact,tau,seed+77)
        k=max(0,B-len(A))
        M=approx_kmedoids(Z,k,seed) if k else np.array([],int)
        sel=np.unique(np.r_[A,M])
        return fill_maximin(Z,sel,B)
    if method=='Input-only':
        return approx_kmedoids(inp,B,seed)
    if method=='Impact-only':
        return approx_kmedoids(impact,B,seed)
    if method=='Joint-no-tail':
        return approx_kmedoids(Z,B,seed)
    if method=='Input+tail':
        A=tail_anchors(np.c_[inp, np.zeros_like(impact)],impact,tau,seed+77)
        k=max(0,B-len(A)); M=approx_kmedoids(inp,k,seed) if k else np.array([],int)
        sel=np.unique(np.r_[A,M]); return fill_maximin(inp,sel,B)
    if method=='Random':
        return np.random.default_rng(seed).choice(len(theta),size=B,replace=False)
    raise ValueError(method)


def metrics(theta,sel,tau=.05):
    inp,R,impact=scaled_spaces(theta)
    din=cdist(inp,inp[sel]).min(1)
    dim=cdist(impact,impact[sel]).min(1)
    hits=[]; terr=[]
    for i in range(impact.shape[1]):
        loq=np.quantile(impact[:,i],tau); hiq=np.quantile(impact[:,i],1-tau)
        for mask in [impact[:,i]<=loq,impact[:,i]>=hiq]:
            ids=np.where(mask)[0]
            hits.append(float(np.intersect1d(sel,ids).size>0))
            terr.append(float(dim[ids].mean()))
    return dict(input_mean=din.mean(),input_p95=np.quantile(din,.95),impact_mean=dim.mean(),impact_p95=np.quantile(dim,.95),tail_hit=np.mean(hits),tail_error=np.mean(terr))

# Main 10,000-scenario illustration with singularity guard
T=generate_independent(10000,202700)
inp,R,impact=scaled_spaces(T)
# class by exact thirds on normalized impacts
edges=np.array([-1,-2/3,-1/3,0,1/3,2/3,1.0])
cls=np.empty_like(impact,dtype=int)
for i in range(3):
    cls[:,i]=np.minimum(np.searchsorted(edges,impact[:,i],side='right')-1,5)
# medoids 2 per nonempty class, input space; deterministic seeds
selected_by_obj=[]
for i in range(3):
    obj=[]
    for j in range(6):
        ids=np.where(cls[:,i]==j)[0]
        if len(ids)==0: continue
        k=min(2,len(ids))
        local=deterministic_two_medoids(inp[ids], ids+1, k=k)
        obj.extend(ids[local].tolist())
    selected_by_obj.append(obj)
union=sorted(set(sum(selected_by_obj,[])))
rows=[]
for idx in union:
    flags=[f'f_{i+1}' for i,o in enumerate(selected_by_obj) if idx in o]
    f=objectives(T[idx])[:3][0]
    rows.append(dict(scenario_id=idx+1,alpha=T[idx,0],beta=T[idx,1],delta=T[idx,2],zeta=T[idx,3],eta=T[idx,4],r=T[idx,5],
                     f1=f[0],f2=f[1],f3=f[2],R1=R[idx,0],R2=R[idx,1],R3=R[idx,2],Rd1=impact[idx,0],Rd2=impact[idx,1],Rd3=impact[idx,2],
                     class1=cls[idx,0],class2=cls[idx,1],class3=cls[idx,2],selected_for='/'.join(flags)))
tab4=pd.DataFrame(rows)
tab4.to_csv(OUT/'table4_selected_scenarios_v10.csv',index=False)
occup=np.array([[np.sum(cls[:,i]==j) for j in range(6)] for i in range(3)])
pd.DataFrame(occup,index=['f1','f2','f3'],columns=['N3','N2','N1','P1','P2','P3']).to_csv(OUT/'class_occupancies_v10.csv')

# Figures 2-3 from exact same ensemble
fig,ax=plt.subplots(figsize=(8,5))
labels=[r'$R_{F_1}^{(s)}$',r'$R_{F_2}^{(s)}$',r'$R_{F_3}^{(s)}$']
for i in range(3):
    ax.hist(R[:,i],bins=80,density=True,histtype='step',label=labels[i])
ax.set_xlabel('Signed reference-relative scenario impact'); ax.set_ylabel('Density'); ax.legend(frameon=False); fig.tight_layout()
fig.savefig(FIG/'relative_impacts_v10.pdf'); plt.close(fig)
fig,ax=plt.subplots(figsize=(7.2,4.8)); ax.boxplot([R[:,0],R[:,1],R[:,2]],tick_labels=labels); ax.set_ylabel('Signed reference-relative scenario impact'); ax.set_xlabel('Objective'); fig.tight_layout(); fig.savefig(FIG/'boxplots_impacts_v10.pdf'); plt.close(fig)

# Repeated experiments
methods=['Proposed','Input-only','Impact-only','Joint-no-tail','Input+tail','Random']
recs=[]
for ens in ['independent','correlated']:
    for h in range(15):
        theta=generate_independent(2500,202700+h) if ens=='independent' else generate_correlated(2500,202700+h)
        for B in [16,32,64]:
            seed=9000+h+100*B
            for method in methods:
                sel=select_method(theta,B,method,seed)
                rec=dict(ensemble=ens,rep=h,budget=B,method=method); rec.update(metrics(theta,sel)); recs.append(rec)
ab=pd.DataFrame(recs); ab.to_csv(OUT/'water_repeated_budget_ablation_v10.csv',index=False)

# summary with Student t CI
summary=[]
crit=student_t.ppf(.975,14)
for keys,g in ab.groupby(['ensemble','budget','method'],sort=False):
    row=dict(zip(['ensemble','budget','method'],keys))
    for col in ['input_mean','input_p95','impact_mean','impact_p95','tail_hit','tail_error']:
        row[col]=g[col].mean(); row[col+'_sd']=g[col].std(ddof=1); row[col+'_ci95']=crit*g[col].std(ddof=1)/np.sqrt(len(g))
    summary.append(row)
sumdf=pd.DataFrame(summary); sumdf.to_csv(OUT/'water_repeated_budget_summary_v10.csv',index=False)

# paired tests B32 proposed vs selected comparators
pairs=[]
for ens in ['independent','correlated']:
    sub=ab[(ab.ensemble==ens)&(ab.budget==32)]
    p=sub[sub.method=='Proposed'].sort_values('rep')
    for comp in ['Input-only','Joint-no-tail','Input+tail']:
        c=sub[sub.method==comp].sort_values('rep')
        for metric in ['input_mean','impact_mean','tail_error']:
            stat,pv=wilcoxon(p[metric].to_numpy(),c[metric].to_numpy(),alternative='two-sided',zero_method='wilcox')
            pairs.append(dict(ensemble=ens,comparison=f'Proposed vs {comp}',metric=metric,mean_diff=float((p[metric].to_numpy()-c[metric].to_numpy()).mean()),wilcoxon_stat=float(stat),p_value=float(pv)))
pd.DataFrame(pairs).to_csv(OUT/'water_paired_tests_B32_v10.csv',index=False)

# lambda/tau sensitivity on first independent ensemble
base=generate_independent(2500,202700)
ls=[]
for lam in [.1,.25,.5,.75,1.,1.5,2.,3.]:
    sel=select_method(base,32,'Proposed',9000+0+3200,lam=lam,tau=.05); m=metrics(base,sel,tau=.05); ls.append(dict(lambda_value=lam,**m))
pd.DataFrame(ls).to_csv(OUT/'lambda_sensitivity_v10.csv',index=False)
ts=[]
for tau in [.025,.05,.075,.10,.15]:
    sel=select_method(base,32,'Proposed',9000+0+3200,lam=.5,tau=tau); m=metrics(base,sel,tau=tau); ts.append(dict(tau=tau,**m))
pd.DataFrame(ts).to_csv(OUT/'tail_sensitivity_v10.csv',index=False)

# singularity-guard sensitivity: main ensemble diagnostics, same seed, several guard widths
sg=[]
for guard in [1e-4,5e-4,1e-3]:
    th=generate_independent(10000,202700,guard=guard)
    ii,RR,II=scaled_spaces(th)
    sg.append(dict(beta_guard=guard,min_abs_beta_minus_2_28=np.min(np.abs(th[:,1]-2.28)),f1_min=objectives(th)[:,0].min(),f1_p01=np.quantile(objectives(th)[:,0],.01),R1_min=RR[:,0].min(),Rd1_min=II[:,0].min()))
pd.DataFrame(sg).to_csv(OUT/'beta_guard_sensitivity_v10.csv',index=False)

# repeated-tradeoff figures and budget curves
for ens in ['independent','correlated']:
    sub=sumdf[(sumdf.ensemble==ens)&(sumdf.budget==32)]
    fig,ax=plt.subplots(figsize=(6.8,5));
    for _,r in sub.iterrows(): ax.scatter(r.input_mean,r.impact_mean); ax.text(r.input_mean,r.impact_mean,r.method,fontsize=8)
    ax.set_xlabel('Mean input-space representation error'); ax.set_ylabel('Mean impact-space representation error'); fig.tight_layout(); fig.savefig(FIG/f'repeated_tradeoff_{ens}_v10.pdf'); plt.close(fig)
for metric,fn,ylabel in [('input_mean','budget_input_independent_v10.pdf','Mean input-space representation error'),('impact_mean','budget_impact_independent_v10.pdf','Mean impact-space representation error')]:
    fig,ax=plt.subplots(figsize=(7,4.8))
    sub=sumdf[sumdf.ensemble=='independent']
    for method in methods:
        g=sub[sub.method==method].sort_values('budget'); ax.plot(g.budget,g[metric],marker='o',label=method)
    ax.set_xlabel('Scenario budget B'); ax.set_ylabel(ylabel); ax.legend(fontsize=7,frameon=False); fig.tight_layout(); fig.savefig(FIG/fn); plt.close(fig)
# lambda/tau figures
ldf=pd.read_csv(OUT/'lambda_sensitivity_v10.csv'); fig,ax=plt.subplots(figsize=(6.8,4.6)); ax.plot(ldf.lambda_value,ldf.input_mean,marker='o',label='Input mean'); ax.plot(ldf.lambda_value,ldf.impact_mean,marker='o',label='Impact mean'); ax.set_xlabel('Joint-space scaling parameter lambda'); ax.set_ylabel('Mean representation error'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG/'lambda_tradeoff_v10.pdf'); plt.close(fig)
tdf=pd.read_csv(OUT/'tail_sensitivity_v10.csv'); fig,ax=plt.subplots(figsize=(6.8,4.6)); ax.plot(tdf.tau,tdf.input_mean,marker='o',label='Input mean'); ax.plot(tdf.tau,tdf.impact_mean,marker='o',label='Impact mean'); ax.set_xlabel('Protected tail fraction tau'); ax.set_ylabel('Mean representation error'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG/'tail_sensitivity_v10.pdf'); plt.close(fig)

print('FBASE',FBASE)
print('occupancies\n',occup)
print('selected counts',[len(x) for x in selected_by_obj],'union',len(union),'duplicates',sum(len(x) for x in selected_by_obj)-len(union))
print('guard sensitivity\n',pd.read_csv(OUT/'beta_guard_sensitivity_v10.csv').to_string(index=False))
