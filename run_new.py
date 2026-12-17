from pathlib import Path
exec(Path('supplementary/reproduce_all_v10.py').read_text().split('# Main 10,000-scenario')[0].replace('OUT=Path(__file__).resolve().parent','OUT=Path.cwd()'))
from scipy.cluster.hierarchy import linkage,cut_tree
from sklearn.tree import DecisionTreeRegressor
rows=[]
for kind,gen in [('Independent',generate_independent),('Correlated',generate_correlated)]:
 for h in range(15):
  T=gen(2500,202700+h); X,_,I=scaled_spaces(T); B=32; seed=12200+h
  def reps(labels,space):
   return np.array([ids[np.argmin(cdist(space[ids],space[ids]).sum(1))] for l in np.unique(labels) for ids in [np.flatnonzero(labels==l)]])
  tree=DecisionTreeRegressor(max_leaf_nodes=B,random_state=seed).fit(X,I)
  sels={'Proposed':select_method(T,B,'Proposed',seed),'Maximin (input)':fill_maximin(X,[np.argmin(np.linalg.norm(X-X.mean(0),axis=1))],B),'Ward (input)':reps(cut_tree(linkage(X,method='ward'),n_clusters=B).ravel(),X),'Regression tree':reps(tree.apply(X),I),'Random':select_method(T,B,'Random',seed)}
  for name,s in sels.items():
   assert len(set(s))==B
   vulnerable=(T[:,1]>=2.273)&(T[:,1]<=2.286)
   rows.append(dict(ensemble=kind,rep=h,method=name,**metrics(T,s),vulnerable_share=vulnerable[s].mean()))
df=pd.DataFrame(rows); df.to_csv('new_comparison_raw.csv',index=False); print(df.groupby(['ensemble','method']).mean(numeric_only=True).round(4).to_string())
