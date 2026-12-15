"""Bootstrap ghép cặp theo nhóm ảnh cho ba cột B1, B2 và B3."""
import numpy as np

ARMS = ("B1", "B2", "B3")
PAIRS=((1,0),(2,1),(2,0))
def paired(matrix: np.ndarray, labels: np.ndarray) -> dict:
    """Lấy mẫu cả cụm với hoàn lại và giữ trọng số mỗi câu."""
    codes,inverse=np.unique(labels,return_inverse=True)
    diffs=np.column_stack([matrix[:,r]-matrix[:,l] for r,l in PAIRS])
    g=len(codes)
    totals=np.zeros((g,3))
    np.add.at(totals,inverse,diffs)
    sizes=np.bincount(inverse)
    rng=np.random.default_rng(42)
    draws=[]
    for _ in range(100):
        ix=rng.integers(0,g,size=(100,g))
        draws.append(totals[ix].sum(1)/sizes[ix].sum(1)[:,None])
    ci=np.quantile(np.vstack(draws),[.025,.975],axis=0)
    res={}
    for j,(r,l) in enumerate(PAIRS):
        v=diffs[:,j]
        res[ARMS[r]+"-"+ARMS[l]]=dict(delta=float(v.mean()),ci=ci[:,j].tolist(),
            wins=int(sum(v>0)),ties=int(sum(v==0)),losses=int(sum(v<0)))
    return res
