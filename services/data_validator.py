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
    for col in numeric.columns:
        bad=int((df[col]<0).sum()) if any(k in str(col).lower() for k in ['temperature','pressure','speed','rpm','torque','vibration','voltage','wear','hours']) else 0
        if bad: issues.append({'issue':f'Negative values: {col}','count':bad,'level':'warning'})
    return {'rows':len(df),'columns':len(df.columns),'missing_cells':missing,'duplicate_rows':duplicates,'mapping':mapping,'issues':issues}
