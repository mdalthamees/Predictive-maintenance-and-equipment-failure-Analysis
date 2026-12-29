import pandas as pd
import numpy as np


def _unit(column):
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


def _action(sensor):
    name=str(sensor).lower()
    if 'temperature' in name:
        return 'Verify cooling and temperature instrumentation; inspect heat sources and thermal protection.'
    if 'vibration' in name:
        return 'Inspect alignment, bearings, fasteners, and rotating assembly.'
    if 'pressure' in name:
        return 'Check pressure controls, seals, regulators, and blockage indicators.'
    if 'rpm' in name or 'speed' in name:
        return 'Verify drive controls, load, and rotational-speed limits.'
    if 'torque' in name:
        return 'Inspect load conditions, coupling, and drive system.'
    if 'wear' in name:
        return 'Inspect the worn component and schedule replacement before the next operating cycle.'
    if 'current' in name or 'amp' in name:
        return 'Inspect electrical load, motor windings, and connection integrity.'
    return 'Verify the sensor, operating range, and associated equipment condition.'


def detect_machine_weaknesses(df, profile=None):
    if df is None or df.empty:
        return []
    profile=profile or {}
    machine_id=profile.get('machine_id')
    machine_name=profile.get('machine_name')
    timestamp=profile.get('timestamp')
    sensors=[column for column in profile.get('sensor_columns',[]) if column in df.columns]
    if not sensors:
        sensors=df.select_dtypes(include='number').columns.tolist()
        excluded={machine_id,machine_name,timestamp}
        excluded.update([column for column in df.columns if str(column).lower() in {'operating_hours','downtime_hours','maintenance_cost'}])
        sensors=[column for column in sensors if column not in excluded]
    if not machine_id or machine_id not in df.columns:
        return []

    findings=[]
    for machine,group in df.groupby(machine_id,dropna=True):
        ordered=group
        if timestamp and timestamp in group.columns:
            ordered=group.assign(_detected_time=pd.to_datetime(group[timestamp],errors='coerce')).sort_values(
                '_detected_time',na_position='first',kind='stable'
            )
        label=str(machine)
        if machine_name and machine_name in group.columns:
            names=group[machine_name].dropna().astype(str).unique().tolist()
            if len(names)==1:
                label=names[0]
        for sensor in sensors:
            readings=pd.to_numeric(ordered[sensor],errors='coerce').replace([np.inf,-np.inf],np.nan).dropna()
            if readings.empty:
                continue
            q1=float(readings.quantile(.25))
            q3=float(readings.quantile(.75))
            median=float(readings.median())
            iqr=q3-q1
            lower=max(float(readings.min()),q1-1.5*iqr) if iqr>0 else float(readings.min())
            upper=min(float(readings.max()),q3+1.5*iqr) if iqr>0 else float(readings.max())
            all_readings=pd.to_numeric(df[sensor],errors='coerce').replace([np.inf,-np.inf],np.nan).dropna()
            if all_readings.empty:
                continue
            lower_range=float(all_readings.quantile(.05))
            upper_range=float(all_readings.quantile(.95))
            latest=float(readings.iloc[-1])
            if latest < lower_range:
                direction='below'
                distance=lower_range-latest
            elif latest > upper_range:
                direction='above'
                distance=latest-upper_range
            else:
                continue
            span=max(abs(upper_range-lower_range),1.0)
            ratio=distance/span
            severity='High' if ratio>=0.50 else ('Medium' if ratio>=0.20 else 'Low')
            unit=_unit(sensor)
            display_range=f'{lower_range:.2f} to {upper_range:.2f}'
            if unit:
                display_range=f'{lower_range:.2f} to {upper_range:.2f} {unit}'
                reading=f'{latest:.2f} {unit}'
            else:
                reading=f'{latest:.2f}'
            findings.append({
                'machine_id':str(machine),
                'machine_name':label,
                'sensor':sensor,
                'sensor_label':str(sensor).replace('_',' ').replace('-',' ').title(),
                'actual':reading,
                'actual_value':latest,
                'reference':f'Statistical 5th-95th percentile range: {display_range}',
                'severity':severity,
                'reason':f'The latest reading is {direction} the dataset 5th-95th percentile range.',
                'action':_action(sensor),
                'unit':unit
            })
    severity_order={'High':0,'Medium':1,'Low':2}
    findings.sort(key=lambda item:(severity_order[item['severity']],item['machine_name'],item['sensor']))
    return findings
