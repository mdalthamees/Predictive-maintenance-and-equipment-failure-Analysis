from pathlib import Path
import pandas as pd
ALIASES = {
 'machine_id':['machine_id','machine id','udi','product id','asset_id','asset id'],
 'timestamp':['timestamp','datetime','date','time'], 'machine_type':['machine_type','machine type','type'],
 'air_temperature':['air_temperature','air temperature [k]','air temperature','temperature'],
 'process_temperature':['process_temperature','process temperature [k]','process temperature'],
 'rotational_speed':['rotational_speed','rotational speed [rpm]','rpm','speed'],
 'torque':['torque','torque [nm]'], 'tool_wear':['tool_wear','tool wear [min]','tool wear'],
 'vibration':['vibration','vibration [mm/s]'], 'pressure':['pressure'], 'voltage':['voltage'],
 'machine_failure':['machine_failure','machine failure','failure','failure status','failed'] ,
 'failure_type':['failure_type','failure type'], 'downtime_hours':['downtime_hours','downtime hours','downtime'],
 'maintenance_cost':['maintenance_cost','maintenance cost','cost'], 'operating_hours':['operating_hours','operating hours']
}
def detect_columns(columns, mapping=None):
    if mapping:
        out={}
        for canonical in ('machine_id','timestamp','machine_name','machine_failure','failure_target','downtime_hours','operating_hours'):
            role='machine_failure' if canonical=='machine_failure' else canonical
            value=mapping.get(role)
            if canonical=='machine_failure' and not value:
                value=mapping.get('failure_target')
            if value and value in columns:
                out[canonical if canonical!='machine_name' else 'machine_type']=value
        if mapping.get('machine_id'): out['machine_id']=mapping['machine_id']
        if mapping.get('machine_name'): out['machine_type']=mapping['machine_name']
        if mapping.get('timestamp'): out['timestamp']=mapping['timestamp']
        if mapping.get('failure_target'): out['machine_failure']=mapping['failure_target']
        if len(out):
            return out
    lookup={str(c).strip().lower():c for c in columns}; out={}
    for canonical, names in ALIASES.items():
        for name in names:
            if name in lookup: out[canonical]=lookup[name]; break
    return out

def load_frame(path, sheet_name=0):
    path=Path(path)
    if path.suffix.lower()=='.csv': df=pd.read_csv(path)
    elif path.suffix.lower() in {'.xlsx','.xlsm','.xls'}:
        df=pd.read_excel(path, sheet_name=sheet_name)
    else: raise ValueError('Only CSV and Excel files are supported.')
    if df.empty: raise ValueError('The uploaded dataset is empty.')
    return df

def read_sample(path): return pd.read_csv(path)
