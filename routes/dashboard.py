from flask import Blueprint, render_template, request
from services.analytics_engine import analytics_summary
from services.active_dataset import get_active_dataset, get_active_profile
from services.column_detection import filter_by_machine, get_unique_machines
from services.dashboard_charts import build_dashboard_charts
from services.equipment_health import calculate_dynamic_health
from ml.anomaly_detection import detect_anomalies
bp=Blueprint('dashboard',__name__)

@bp.get('/')
def overview():
    df,active=get_active_dataset(); s=analytics_summary(df)
    profile=get_active_profile(df,active)
    machine_options=get_unique_machines(df,profile) if profile else []
    if profile:
        df=filter_by_machine(df,profile,request.args.get('machine'))
        s=analytics_summary(df,profile)
    anomaly_rows=detect_anomalies(df,profile)
    health_rows,_=calculate_dynamic_health(df,profile)
    charts=build_dashboard_charts(df,profile,health_rows)
    machine_id=profile.get('machine_id') if profile else None
    total_machines=int(df[machine_id].nunique()) if machine_id and machine_id in df.columns else len(df)
    status_counts={row['status']:0 for row in health_rows}
    for row in health_rows:
        status_counts[row['status']]=status_counts.get(row['status'],0)+1
    kpis={
        'total_machines':total_machines,
        'total_records':len(df),
        'healthy_machines':status_counts.get('Green',0),
        'warning_machines':status_counts.get('Yellow',0),
        'critical_machines':status_counts.get('Red',0),
        'detected_anomalies':len(anomaly_rows),
        'maintenance_machines':sum(1 for row in health_rows if row['status']!='Green')
    }
    return render_template('dashboard.html',page='Overview',summary=s,kpis=kpis,
                           charts=charts,health_rows=health_rows,demo=True,
                           machine_options=machine_options)
