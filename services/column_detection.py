import re
import pandas as pd


def _normalized(value):
    return re.sub(r'[^a-z0-9]+', ' ', str(value).strip().lower()).strip()


def _best_match(df, patterns, dtype_match=None, exclude=None):
    exclude=set(exclude or [])
    best=None
    for column in df.columns:
        if column in exclude:
            continue
        name=_normalized(column)
        score=0
        for pattern, weight in patterns:
            if re.search(pattern, name):
                score=max(score,weight)
        if dtype_match:
            score=score+dtype_match(column)
        if score>0 and (best is None or score>best[0]):
            best=(score,str(column))
    return best[1] if best else None


def detect_column_profile(df):
    columns=[str(column) for column in df.columns]
    numerical=[str(column) for column in df.select_dtypes(include='number').columns]
    categorical=[str(column) for column in df.select_dtypes(include=['object','category','bool']).columns]
    date_columns=[]

    for column in df.columns:
        name=_normalized(column)
        if re.search(r'\b(date|time|timestamp|datetime|created|occurred|recorded)\b', name):
            date_columns.append(str(column))
            continue
        if column not in numerical and df[column].dtype == 'object':
            sample=df[column].dropna().astype(str).head(100)
            if len(sample)>=2:
                parsed=pd.to_datetime(sample,errors='coerce')
                if parsed.notna().mean()>=0.8:
                    date_columns.append(str(column))

    machine_id=_best_match(df, [
        (r'\b(machine|asset|equipment|unit|device|asset|apparatus|plant)\b.*\b(id|identifier|number|code|key|tag|serial)\b',100),
        (r'\b(id|identifier|number|code|key|tag|serial)\b.*\b(machine|asset|equipment|unit|device|apparatus)\b',100),
        (r'\b(machine[_ -]?id|asset[_ -]?id|equipment[_ -]?id|unit[_ -]?id|device[_ -]?id|serial[_ -]?number)\b',95),
        (r'\b(machine|asset|equipment|unit|device)\b',70),
        (r'\b(udi|product id)\b',60)
    ])

    machine_name=_best_match(df, [
        (r'\b(machine|asset|equipment|device|unit)\b.*\b(name|description|model|type)\b',100),
        (r'\b(name|description|model)\b.*\b(machine|asset|equipment|device|unit)\b',100),
        (r'\b(machine[_ -]?name|asset[_ -]?name|equipment[_ -]?name|device[_ -]?name|machine[_ -]?type|equipment[_ -]?type)\b',95),
        (r'\b(industrial[_ -]?\w+[_ -]?name|motor[_ -]?name|pump[_ -]?model|compressor[_ -]?name|conveyor[_ -]?name|equipment[_ -]?description|machine[_ -]?description)\b',90),
        (r'\b(name|description|model|type)\b',75),
        (r'\b(type|class|category|model)\b',70)
    ], exclude={machine_id} if machine_id else None)

    timestamp=_best_match(df, [
        (r'\btimestamp\b',100),
        (r'\b(datetime|date[_ -]?time)\b',95),
        (r'\b(observed|recorded|occurred|created|event)\b.*\b(at|time|date|timestamp)\b',90),
        (r'\b(observed_at|recorded_at|occurred_at|created_at|event_time|reading_timestamp)\b',95),
        (r'\b(date|recorded_at|occurred_at|created_at)\b',80),
        (r'\btime\b',70)
    ])

    failure=_best_match(df, [
        (r'\b(failure|failed|breakdown|fault|defect|malfunction)\b.*\b(status|target|flag|label|indicator|event|type|class)?\b',100),
        (r'\b(target|label|class|outcome|response)\b.*\b(failure|fault|breakdown|defect|machine)?\b',95),
        (r'\b(machine[_ -]?failure|failure[_ -]?status|failure[_ -]?flag|failure[_ -]?target)\b',95),
        (r'\b(failure|fault|breakdown|defect|malfunction)\b',85),
        (r'\b(status|state|condition|health)\b',55),
        (r'\b(target|label|class)\b',65)
    ])

    sensor_columns=[]
    for column in numerical:
        name=_normalized(column)
        if column in {machine_id,timestamp,failure}:
            continue
        if re.search(r'\b(id|identifier|number|code|key|serial|index|row|cost|price|downtime|operating[_ -]?hours)\b', name):
            continue
        sensor_columns.append(column)

    return {
        'machine_id':machine_id,
        'machine_name':machine_name,
        'timestamp':timestamp,
        'failure_target':failure,
        'sensor_columns':sensor_columns,
        'numerical_columns':numerical,
        'categorical_columns':[column for column in categorical if column not in date_columns],
        'date_columns':date_columns,
        'columns':columns,
        'confidence':{
            'machine_id':'high' if machine_id else 'none',
            'machine_name':'high' if machine_name else 'none',
            'timestamp':'high' if timestamp else 'none',
            'failure_target':'high' if failure else 'none'
        }
    }


def apply_manual_mapping(df, profile, manual_mapping):
    profile=dict(profile)
    for role in ('machine_id','machine_name','timestamp','failure_target'):
        value=manual_mapping.get(role)
        if value in ('','None',None):
            value=profile.get(role)
        if value not in df.columns:
            value=None
        profile[role]=value
    sensors=manual_mapping.get('sensor_columns',[])
    if isinstance(sensors,str):
        sensors=[item for item in sensors.split(',') if item]
    profile['sensor_columns']=[column for column in sensors if column in df.columns]
    return profile


def get_unique_machines(df, profile):
    machine_id=profile.get('machine_id')
    machine_name=profile.get('machine_name')
    if not machine_id or machine_id not in df.columns:
        return []
    rows=[]
    for machine_id_value in df[machine_id].dropna().drop_duplicates():
        group=df[df[machine_id].eq(machine_id_value)]
        label=str(machine_id_value)
        if machine_name and machine_name in df.columns:
            names=group[machine_name].dropna().astype(str).unique().tolist()
            if len(names)==1:
                label=f"{names[0]} ({machine_id_value})"
        rows.append({'value':str(machine_id_value),'label':label})
    return rows


def filter_by_machine(df, profile, machine_value):
    if not machine_value:
        return df
    machine_id=profile.get('machine_id')
    if not machine_id or machine_id not in df.columns:
        return df
    return df[df[machine_id].astype(str).eq(str(machine_value))].copy()
