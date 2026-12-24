import pandas as pd
from services.weakness_detection import detect_machine_weaknesses
from ml.prediction_engine import load_engine
from pathlib import Path


def _schedule_columns(df):
    result={'scheduled':None,'due':None,'next':None,'last':None,'completed':None}
    for column in df.columns:
        name=str(column).strip().lower().replace('_',' ').replace('-',' ')
        if any(term in name for term in ('next maintenance','next service','planned maintenance','maintenance schedule','scheduled maintenance','service due','due date')):
            result['scheduled']=str(column)
        if 'next' in name and ('maintenance' in name or 'service' in name):
            result['next']=str(column)
        if 'due' in name:
            result['due']=str(column)
        if any(term in name for term in ('last maintenance','last service','last inspection','maintenance date','service date','completed date')):
            result['last']=str(column)
        if 'completed' in name:
            result['completed']=str(column)
    return result


def maintenance_recommendations(df,profile=None,engine_path=None,local_updates=None):
    profile=profile or {}
    local_updates=local_updates or []
    machine_id=profile.get('machine_id')
    machine_name=profile.get('machine_name')
    if not machine_id or machine_id not in df.columns:
        return []
    weaknesses=detect_machine_weaknesses(df,profile)
    weakness_counts={}
    for item in weaknesses:
        weakness_counts[item['machine_id']] = weakness_counts.get(item['machine_id'],0)+1

    risk_by_machine={}
    if engine_path and Path(engine_path).exists():
        try:
            artifact=load_engine(engine_path)
            pipeline=artifact.get('pipeline')
            features=artifact.get('feature_columns',[])
            if pipeline is not None and features:
                latest=df.copy()
                timestamp=profile.get('timestamp')
                if timestamp and timestamp in latest.columns:
                    latest['_sort']=pd.to_datetime(latest[timestamp],errors='coerce')
                    latest=latest.sort_values('_sort',na_position='first')
                latest=latest.drop_duplicates(subset=[machine_id],keep='last')
                X=latest.reindex(columns=features)
                probabilities=pipeline.predict_proba(X)[:,1] if hasattr(pipeline,'predict_proba') else pipeline.predict(X)
                for row,probability in zip(latest.to_dict('records'),probabilities):
                    risk_by_machine[str(row.get(machine_id))]=float(probability)
        except Exception:
            risk_by_machine={}

    schedule=_schedule_columns(df)
    today=pd.Timestamp.today().normalize()
    recommendations=[]
    for machine,group in df.groupby(machine_id,dropna=True):
        machine=str(machine)
        label=machine
        if machine_name and machine_name in group.columns:
            names=group[machine_name].dropna().astype(str).unique().tolist()
            if len(names)==1:
                label=names[0]
        count=weakness_counts.get(machine,0)
        risk=risk_by_machine.get(machine)
        failure=False
        failure_column=profile.get('failure_target')
        if failure_column and failure_column in group.columns:
            text=group[failure_column].astype(str).str.lower()
            numeric=pd.to_numeric(group[failure_column],errors='coerce')
            failure=bool(numeric.fillna(0).gt(0).any() or text.isin(['failure','failed','fault','defect','yes','true','down']).any())

        if failure or (risk is not None and risk>=0.65) or count>=3:
            priority='Critical'
        elif risk is not None and risk>=0.35 or count>0:
            priority='High'
        else:
            priority='Low'

        if count:
            inspection='Inspect sensor instrumentation and the abnormal machine components identified in Weakness Detection.'
            corrective='Correct the abnormal condition, verify post-correction readings, and document the maintenance update.'
        elif failure:
            inspection='Inspect failure evidence and the affected machine before return to service.'
            corrective='Complete corrective maintenance and record actual completion data.'
        else:
            inspection='Routine condition inspection.'
            corrective='Continue planned monitoring; no corrective action is indicated by current dataset evidence.'

        upcoming=None
        overdue=None
        date_column=schedule['scheduled'] or schedule['next'] or schedule['due']
        if date_column and date_column in group.columns:
            dates=pd.to_datetime(group[date_column],errors='coerce').dropna()
            if len(dates):
                upcoming=str(dates.max().date())
                if dates.max().normalize()<today:
                    overdue=upcoming

        history=[update for update in local_updates if str(update.get('machine_id'))==machine]
        recommendations.append({
            'machine_id':machine,
            'machine_name':label,
            'priority':priority,
            'inspection':inspection,
            'corrective_action':corrective,
            'upcoming_maintenance':upcoming,
            'overdue_maintenance':overdue,
            'maintenance_history':history,
            'weakness_count':count,
            'failure_label':failure,
            'model_risk':round(risk,4) if risk is not None else None
        })
    priority_order={'Critical':0,'High':1,'Medium':2,'Low':3}
    recommendations.sort(key=lambda item:(priority_order[item['priority']],item['machine_name']))
    return recommendations


def maintenance_schedule_frame(recommendations):
    rows=[]
    for item in recommendations:
        if item['upcoming_maintenance']:
            rows.append({'machine':item['machine_name'],'date':item['upcoming_maintenance'],
                         'priority':item['priority'],'status':'Overdue' if item['overdue_maintenance'] else 'Upcoming'})
    return pd.DataFrame(rows)
