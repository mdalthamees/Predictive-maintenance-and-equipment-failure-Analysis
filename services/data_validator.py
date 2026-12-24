import pandas as pd
from .data_loader import detect_columns

def validate_data(df):
    mapping=detect_columns(df.columns)
    issues=[]
    missing=int(df.isna().sum().sum())
    duplicates=int(df.duplicated().sum())
    if missing: issues.append({'issue':'Missing values','count':missing,'level':'warning'})
    if duplicates: issues.append({'issue':'Duplicate rows','count':duplicates,'level':'warning'})
    if 'timestamp' in mapping:
        parsed=pd.to_datetime(df[mapping['timestamp']],errors='coerce')
        invalid=int(parsed.isna().sum())
        if invalid: issues.append({'issue':'Invalid timestamps','count':invalid,'level':'warning'})
    numeric=df.select_dtypes(include='number')
    numeric_columns=numeric.columns.tolist()
    categorical_columns=df.select_dtypes(include=['object','category','bool']).columns.tolist()
    date_columns=[]
    for col in df.columns:
        name=str(col).strip().lower()
        if any(token in name for token in ('date','time','timestamp','datetime')):
            date_columns.append(str(col))
            continue
        if col not in numeric_columns and df[col].dtype == 'object':
            sample=df[col].dropna().astype(str).head(100)
            if len(sample)>=2:
                parsed=pd.to_datetime(sample,errors='coerce')
                if parsed.notna().mean()>=0.8:
                    date_columns.append(str(col))
    categorical_columns=[col for col in categorical_columns if str(col) not in date_columns]
    missing_by_column={str(col):int(count) for col,count in df.isna().sum().items() if int(count)>0}
    duplicate_ratio=(duplicates/len(df)*100) if len(df) else 0
    missing_ratio=(missing/(len(df)*len(df.columns))*100) if len(df) and len(df.columns) else 0
    quality_score=max(0,round(100-missing_ratio-duplicate_ratio,2))
    for col in numeric.columns:
        bad=int((df[col]<0).sum()) if any(k in str(col).lower() for k in ['temperature','pressure','speed','rpm','torque','vibration','voltage','wear','hours']) else 0
        if bad: issues.append({'issue':f'Negative values: {col}','count':bad,'level':'warning'})
    if missing:
        issues.append({'issue':'Missing values','count':missing,'level':'warning','columns':missing_by_column})
    if duplicates:
        issues.insert(0,{'issue':'Duplicate records','count':duplicates,'level':'warning'})
    return {
        'rows':len(df),
        'columns':len(df.columns),
        'missing_cells':missing,
        'duplicate_rows':duplicates,
        'mapping':mapping,
        'numerical_columns':[str(col) for col in numeric_columns],
        'categorical_columns':[str(col) for col in categorical_columns],
        'date_columns':[str(col) for col in date_columns],
        'missing_by_column':missing_by_column,
        'quality_score':quality_score,
        'issues':issues
    }
