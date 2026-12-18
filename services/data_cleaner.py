import pandas as pd

def clean_data(df):
    out=df.copy(); log=[]
    before=len(out)
    duplicate_count=int(out.duplicated().sum())
    if duplicate_count:
        out=out.drop_duplicates().copy(); log.append({'operation':'Removed exact duplicate rows','affected':duplicate_count})
    for col in out.select_dtypes(include='number').columns:
        n=int(out[col].isna().sum())
        if n:
            median=out[col].median()
            if pd.notna(median): out[col]=out[col].fillna(median)
            log.append({'operation':f'Filled missing numeric values in {col} with median','affected':n})
    for col in out.select_dtypes(include=['object']).columns:
        n=int(out[col].isna().sum())
        if n:
            out[col]=out[col].fillna('Unknown'); log.append({'operation':f'Filled missing categories in {col}','affected':n})
    return out,log
