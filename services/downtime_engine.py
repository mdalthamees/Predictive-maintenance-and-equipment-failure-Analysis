from .data_loader import detect_columns
import pandas as pd

def downtime_summary(df):
 m=detect_columns(df.columns)
 if 'downtime_hours' not in m: return {'available':False,'message':'Downtime is not present in this dataset.'}
 x=pd.to_numeric(df[m['downtime_hours']],errors='coerce').dropna()
 return {'available':bool(len(x)),'total':round(float(x.sum()),2) if len(x) else 0,'average':round(float(x.mean()),2) if len(x) else 0,'message':'Calculated from the uploaded downtime field.'}
