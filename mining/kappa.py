"""usage: python kappa.py coder1.csv coder2.csv   (both need id,is_fault,category)"""
import sys, pandas as pd
from sklearn.metrics import cohen_kappa_score as k
a,b=[pd.read_csv(f).set_index("id").fillna("") for f in sys.argv[1:3]]; j=a.join(b,lsuffix="_1",rsuffix="_2")
print("is_fault kappa",round(k(j.is_fault_1,j.is_fault_2),3),"n",len(j))
y=j[(j.is_fault_1=="Y")&(j.is_fault_2=="Y")]; print("category kappa",round(k(y.category_1,y.category_2),3),"n",len(y))
