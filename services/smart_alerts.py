from pathlib import Path
import hashlib
import json
import pandas as pd
from services.weakness_detection import detect_machine_weaknesses
from ml.prediction_engine import load_engine


def _latest_alert_date(df, profile, machine_id, machine_value):
    timestamp=profile.get('timestamp') if profile else None
    if timestamp and timestamp in df.columns and machine_id:
        selected=df[df[machine_id].astype(str)==str(machine_value)].copy()
        values=pd.to_datetime(selected[timestamp],errors='coerce')
        valid=values.dropna()
        if len(valid):
            return str(valid.max().date())
    return 'Dataset latest observation'


def generate_alerts(df, profile=None, engine_path=None):
    profile=profile or {}
    machine_id=profile.get('machine_id')
    machine_name=profile.get('machine_name')
    if df is None or df.empty:
        return []

    alerts=[]
    for weakness in detect_machine_weaknesses(df,profile,include_normal=True):
        severity={'High':'Red','Medium':'Yellow','Low':'Green'}[weakness['severity']]
        machine_value=weakness['machine_id']
        alerts.append({
            'machine_id':machine_value,
            'machine_name':weakness['machine_name'],
            'alert_date':_latest_alert_date(df,profile,machine_id,machine_value),
            'sensor':weakness['sensor'],
            'sensor_label':weakness['sensor_label'],
            'actual_reading':weakness['actual'],
            'severity':severity,
            'reason':weakness['reason']+' Reference: '+weakness['reference'],
            'action':weakness['action'],
            'source':'Statistical sensor range'
        })

    if engine_path and Path(engine_path).exists():
        try:
            artifact=load_engine(engine_path)
            pipeline=artifact.get('pipeline')
            feature_columns=artifact.get('feature_columns',[])
            if pipeline is not None and machine_id and machine_id in df.columns and feature_columns:
                latest=df.copy()
                timestamp=profile.get('timestamp')
                if timestamp and timestamp in latest.columns:
                    latest['_sort_time']=pd.to_datetime(latest[timestamp],errors='coerce')
                    latest=latest.sort_values('_sort_time',na_position='first')
                latest=latest.drop_duplicates(subset=[machine_id],keep='last')
                X=latest.reindex(columns=feature_columns)
                if hasattr(pipeline,'predict_proba'):
                    probabilities=pipeline.predict_proba(X)[:,1]
                else:
                    probabilities=pipeline.predict(X).astype(float)
                for row,probability in zip(latest.to_dict('records'),probabilities):
                    value=str(row.get(machine_id,'Unknown'))
                    name=value
                    if machine_name and machine_name in row:
                        name=str(row.get(machine_name) or value)
                    if float(probability)>=0.65:
                        severity='Red'
                        reason='Supervised model estimate is 65% or higher for the detected failure target.'
                        action='Prioritize inspection and verify the latest sensor readings before return to service.'
                    elif float(probability)>=0.35:
                        severity='Yellow'
                        reason='Supervised model estimate is between 35% and 65% for the detected failure target.'
                        action='Schedule inspection and continue close monitoring.'
                    else:
                        continue
                    alerts.append({
                        'machine_id':value,
                        'machine_name':name,
                        'alert_date':_latest_alert_date(df,profile,machine_id,value),
                        'sensor':'Prediction model',
                        'sensor_label':'Failure risk estimate',
                        'actual_reading':f'{float(probability):.1%}',
                        'severity':severity,
                        'reason':reason,
                        'action':action,
                        'source':'Supervised prediction'
                    })
        except Exception:
            pass

    return alerts


def alert_history_path(processed_folder,dataset_id):
    if not dataset_id:
        return None
    path=Path(processed_folder)/dataset_id/'alert_history.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    return path


def update_alert_history(alerts,path):
    if path is None:
        return []
    history=[]
    if path.exists():
        try:
            history=json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            history=[]
    existing={hashlib.sha256(json.dumps(item,sort_keys=True).encode('utf-8')).hexdigest():item for item in history}
    for alert in alerts:
        key=hashlib.sha256(json.dumps(alert,sort_keys=True).encode('utf-8')).hexdigest()
        existing[key]=alert
    history=list(existing.values())
    path.write_text(json.dumps(history,ensure_ascii=False,indent=2),encoding='utf-8')
    return history
