import pandas as pd
from sklearn.ensemble import IsolationForest
from services.data_loader import detect_columns

def detect_anomalies(df, profile=None):
    m=detect_columns(df.columns,profile)
    cols=[]
    if profile and profile.get('sensor_columns'):
        cols=[column for column in profile['sensor_columns'] if column in df.columns]
    else:
        cols=[m[k] for k in ['air_temperature','process_temperature','rotational_speed','torque','tool_wear','vibration','pressure','voltage'] if k in m]
    if not cols: return []
    X=df[cols].apply(pd.to_numeric,errors='coerce'); X=X.fillna(X.median()).replace([float('inf'),-float('inf')],0)
    if len(X)<10: return []
    model=IsolationForest(contamination='auto',random_state=42); labels=model.fit_predict(X); scores=model.decision_function(X)
    rows=[]
    for i in range(len(df)):
        if labels[i]==-1:
            rows.append({'machine_id':str(df.iloc[i][m['machine_id']]) if 'machine_id' in m else f'Row {i+1}','timestamp':str(df.iloc[i][m['timestamp']]) if 'timestamp' in m else 'Not supplied','sensor':'Multivariate pattern','actual':'Multiple readings','baseline':'Learned from uploaded sample','deviation':'Unusual combination','score':round(float(scores[i]),4),'severity':'Medium','method':'Isolation Forest'})
    return rows[:250]
