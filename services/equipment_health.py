import pandas as pd
import numpy as np
from .analytics_engine import health_table
from .weakness_detection import detect_machine_weaknesses
from .column_detection import get_unique_machines


def calculate_dynamic_health(df, profile=None):
    if df is None or df.empty:
        return [], 'No dataset rows are available for health analysis.'
    machine_id=profile.get('machine_id') if profile else None
    machine_name=profile.get('machine_name') if profile else None
    timestamp=profile.get('timestamp') if profile else None
    failure=profile.get('failure_target') if profile else None
    sensors=profile.get('sensor_columns',[]) if profile else []
    sensors=[column for column in sensors if column in df.columns]
    if not machine_id or machine_id not in df.columns:
        return [], 'Machine ID detection was not available. Select a machine ID column in Analytics.'

    weaknesses=detect_machine_weaknesses(df,profile)
    weakness_counts={}
    for item in weaknesses:
        machine=str(item['machine_id'])
        weakness_counts[machine]=weakness_counts.get(machine,0)+1

    rows=[]
    for machine,group in df.groupby(machine_id,dropna=True):
        label=str(machine)
        if machine_name and machine_name in group.columns:
            names=group[machine_name].dropna().astype(str).unique().tolist()
            if len(names)==1:
                label=names[0]

        score=100
        reasons=[]
        failed=False
        if failure and failure in group.columns:
            text=group[failure].astype(str).str.strip().str.lower()
            numeric=pd.to_numeric(group[failure],errors='coerce')
            failed=bool(numeric.fillna(0).gt(0).any() or text.isin(['failure','failed','fault','defect','yes','true','critical','down','abnormal']).any())
        if failed:
            score-=40
            reasons.append('A failure-labelled record is present.')

        abnormal_count=weakness_counts.get(str(machine),0)
        score-=min(40,abnormal_count*10)
        if abnormal_count:
            reasons.append(f'{abnormal_count} sensor reading(s) exceed the statistical reference range.')

        available=[]
        abnormal=[]
        latest=group
        if timestamp and timestamp in group.columns:
            parsed=pd.to_datetime(group[timestamp],errors='coerce')
            valid=parsed.notna()
            if valid.any():
                latest=group.loc[valid].sort_values(timestamp,kind='stable').tail(1)
        for sensor in sensors:
            values=pd.to_numeric(latest[sensor],errors='coerce').dropna()
            if len(values):
                reading=float(values.iloc[-1])
                unit=_health_unit(sensor)
                available.append({'sensor':sensor,'reading':reading,'unit':unit})
        abnormal=[item for item in weaknesses if str(item['machine_id'])==str(machine)]

        if score>=75:
            status='Green'
            condition='Healthy operating condition'
        elif score>=50:
            status='Yellow'
            condition='Warning: review operating condition'
        else:
            status='Red'
            condition='Critical: prompt inspection required'

        if abnormal:
            action='Review the abnormal sensor readings, verify instrumentation, and inspect affected components.'
        elif failed:
            action='Inspect failure evidence and complete maintenance before return to service.'
        else:
            action='Continue scheduled monitoring and routine inspection.'

        rows.append({
            'machine_id':str(machine),
            'machine_name':label,
            'health_score':max(0,round(score,1)),
            'status':status,
            'condition':condition,
            'available_sensors':available,
            'abnormal_parameters':[item['sensor'] for item in abnormal],
            'weaknesses':abnormal,
            'reasons':reasons or ['No failure label or detected statistical abnormality was found.'],
            'recommended_action':action,
            'records':len(group)
        })
    rows.sort(key=lambda row:({'Red':0,'Yellow':1,'Green':2}[row['status']],-row['health_score']))
    note=('Health score starts at 100. It is reduced by 40 for a failure-labelled record and 10 per '
          'statistically abnormal sensor reading, up to 40 points. Green >=75, Yellow >=50, and Red <50.')
    return rows,note


def _health_unit(column):
    name=str(column).lower()
    if 'temperature' in name or name.endswith('_c'): return '°C'
    if 'pressure' in name: return 'bar'
    if 'vibration' in name: return 'mm/s'
    if 'rpm' in name or 'speed' in name: return 'rpm'
    if 'torque' in name: return 'Nm'
    if 'hour' in name: return 'h'
    if 'voltage' in name: return 'V'
    if 'current' in name or 'amp' in name: return 'A'
    if 'wear' in name: return 'min'
    return ''

def calculate_health(df, profile=None):
    # Defensible binary health proxy only when a failure label is present.
    rows=health_table(df,profile)
    return rows, 'Health proxy: 100 for machines with no labelled failure in the supplied records; 0 when any failure label is present. This is not a degradation score.'
