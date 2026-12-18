import pandas as pd
from .data_loader import detect_columns

def model_features(df, target_col=None):
    m=detect_columns(df.columns)
    excluded={target_col} if target_col else set()
    excluded.update(v for k,v in m.items() if k in {'machine_failure','failure_type'})
    X=df.drop(columns=[c for c in excluded if c in df.columns],errors='ignore').copy()
    # Identifiers and timestamps can leak ordering/identity rather than condition.
    X=X.drop(columns=[c for c in X.columns if str(c).lower() in {'udi','product id','machine_id','machine id','timestamp','date','datetime'}],errors='ignore')
    X=X.select_dtypes(include=['number','object']).copy()
    for c in X.select_dtypes(include='number').columns: X[c]=X[c].replace([float('inf'),-float('inf')],None)
    return X
