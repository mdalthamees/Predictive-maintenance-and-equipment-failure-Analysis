import pandas as pd
from .data_loader import detect_columns

def analytics_summary(df, profile=None):
    m=detect_columns(df.columns,profile); n=len(df)
    result={'rows':n,'columns':len(df.columns),'total_equipment':0,'healthy':0,'at_risk':0,'critical':0,'failure_records':0,'failure_rate':None,'total_downtime':None,'average_downtime':None,'sensors':[]}
    if 'machine_id' in m: result['total_equipment']=int(df[m['machine_id']].nunique())
    else: result['total_equipment']=n
    if 'machine_failure' in m:
        target=pd.to_numeric(df[m['machine_failure']],errors='coerce').fillna(0)
        result['failure_records']=int((target>0).sum()); result['failure_rate']=round(float((target>0).mean()*100),2)
        result['critical']=result['failure_records']; result['healthy']=max(result['total_equipment']-result['critical'],0)
    else: result['healthy']=result['total_equipment']
    if 'downtime_hours' in m:
        x=pd.to_numeric(df[m['downtime_hours']],errors='coerce').dropna()
        if len(x): result['total_downtime']=round(float(x.sum()),2); result['average_downtime']=round(float(x.mean()),2)
    for key in ['air_temperature','process_temperature','rotational_speed','torque','tool_wear','vibration','pressure','voltage']:
        if key in m: result['sensors'].append({'name':key.replace('_',' ').title(),'column':m[key]})
    if profile:
        for column in profile.get('sensor_columns',[]):
            if column in df.columns:
                name=str(column).replace('_',' ').replace('-',' ').title()
                if not any(sensor['column']==column for sensor in result['sensors']):
                    result['sensors'].append({'name':name,'column':column})
    return result

def health_table(df, profile=None):
    m=detect_columns(df.columns,profile)
    if 'machine_id' not in m: return []
    group=df.groupby(m['machine_id'],dropna=False)
    rows=[]
    for machine,g in group:
        failed=0
        if 'machine_failure' in m: failed=int((pd.to_numeric(g[m['machine_failure']],errors='coerce').fillna(0)>0).any())
        score=0 if failed else 100
        rows.append({'machine_id':str(machine),'records':len(g),'health_score':score,'status':'Critical' if failed else 'Healthy'})
    return rows[:100]
