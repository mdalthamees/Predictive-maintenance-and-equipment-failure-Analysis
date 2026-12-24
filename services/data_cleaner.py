import pandas as pd

def clean_data(df, options=None):
    options=options or {
        'remove_duplicates':True,
        'fill_numeric_median':True,
        'fill_categorical':True
    }
    out=df.copy(); log=[]
    duplicate_count=int(out.duplicated().sum()) if options.get('remove_duplicates') else 0
    if duplicate_count:
        out=out.drop_duplicates().copy(); log.append({'operation':'Removed exact duplicate rows','affected':duplicate_count})
    numeric_columns=out.select_dtypes(include='number').columns if options.get('fill_numeric_median') else []
    for col in numeric_columns:
        n=int(out[col].isna().sum())
        if n:
            median=out[col].median()
            if pd.notna(median): out[col]=out[col].fillna(median)
            log.append({'operation':f'Filled missing numeric values in {col} with median','affected':n})
    categorical_columns=out.select_dtypes(include=['object','category','bool']).columns if options.get('fill_categorical') else []
    for col in categorical_columns:
        n=int(out[col].isna().sum())
        if n:
            out[col]=out[col].fillna('Unknown'); log.append({'operation':f'Filled missing categories in {col}','affected':n})
    if options.get('drop_missing_rows'):
        before=len(out)
        out=out.dropna().copy()
        affected=before-len(out)
        if affected:
            log.append({'operation':'Dropped rows containing missing values','affected':affected})
    if options.get('parse_dates'):
        for col in out.columns:
            name=str(col).strip().lower()
            if any(token in name for token in ('date','time','timestamp','datetime')):
                n=int(out[col].isna().sum())
                out[col]=pd.to_datetime(out[col],errors='coerce')
                log.append({'operation':f'Parsed date/timestamp column {col}','affected':n})
    return out,log
