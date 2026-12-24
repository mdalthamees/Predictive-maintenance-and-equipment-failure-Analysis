import pandas as pd
from services.column_detection import detect_column_profile
from services.smart_alerts import generate_alerts
from services.maintenance_engine_v2 import maintenance_recommendations,maintenance_schedule_frame


def test_alerts_are_created_from_real_sensor_values():
    df=pd.DataFrame({
        'asset_code':['M1','M1','M2','M2'],
        'asset_name':['Motor One','Motor One','Pump One','Pump One'],
        'recorded_at':['2026-01-01','2026-01-02','2026-01-01','2026-01-02'],
        'temperature_c':[60,62,65,140],
        'vibration_mm_s':[2.0,2.1,2.2,9.5],
        'machine_failure':[0,0,0,1]
    })
    profile=detect_column_profile(df)
    alerts=generate_alerts(df,profile,None)
    assert alerts
    assert all(alert['machine_name'] and alert['actual_reading'] for alert in alerts)
    assert all(alert['severity'] in {'Red','Yellow','Green'} for alert in alerts)
    assert all(alert['reason'] and alert['action'] for alert in alerts)


def test_maintenance_recommendations_do_not_invent_dates_or_history():
    df=pd.DataFrame({
        'machine_ref':['A','A','B','B'],
        'machine_description':['Line A','Line A','Line B','Line B'],
        'reading_time':['2026-01-01','2026-01-02','2026-01-01','2026-01-02'],
        'temperature_c':[60,61,62,63],
        'maintenance_status':['normal','normal','normal','normal']
    })
    profile=detect_column_profile(df)
    result=maintenance_recommendations(df,profile,None,[])
    assert len(result)==2
    assert all(item['upcoming_maintenance'] is None for item in result)
    assert all(item['overdue_maintenance'] is None for item in result)
    assert all(item['maintenance_history']==[] for item in result)
    assert maintenance_schedule_frame(result).empty


def test_maintenance_uses_recorded_schedule_and_history():
    df=pd.DataFrame({
        'machine_id':['X','Y'],
        'machine_name':['Conveyor X','Conveyor Y'],
        'timestamp':['2026-01-01','2026-01-02'],
        'vibration_mm_s':[2.0,12.0],
        'next_service_date':['2026-05-10','2026-05-11']
    })
    profile=detect_column_profile(df)
    updates=[{'machine_id':'X','status':'Completed','planned_date':'2026-01-15','notes':'Inspected'}]
    result=maintenance_recommendations(df,profile,None,updates)
    row_by_id={item['machine_id']:item for item in result}
    assert row_by_id['X']['maintenance_history'][0]['status']=='Completed'
    assert row_by_id['X']['upcoming_maintenance']=='2026-05-10'
