import pandas as pd
from services.column_detection import detect_column_profile
from services.dashboard_charts import build_dashboard_charts
from services.weakness_detection import detect_machine_weaknesses
from services.equipment_health import calculate_dynamic_health


def industrial_dataframe():
    return pd.DataFrame({
        'asset_code':['M1','M1','M2','M2','M3','M3'],
        'asset_name':['Motor A','Motor A','Pump B','Pump B','Compressor C','Compressor C'],
        'recorded_at':['2026-01-01','2026-01-02','2026-01-01','2026-01-02','2026-01-01','2026-01-02'],
        'temperature_c':[65,68,72,120,60,61],
        'vibration_mm_s':[2.1,2.3,2.0,8.5,1.9,2.0],
        'pressure_bar':[4.1,4.2,5.0,9.2,3.8,3.9],
        'operating_hours':[100,140,200,240,300,340],
        'machine_failure':[0,0,0,1,0,0]
    })


def test_dashboard_charts_use_supported_dataset_values():
    df=industrial_dataframe()
    profile=detect_column_profile(df)
    health,_=calculate_dynamic_health(df,profile)
    charts=build_dashboard_charts(df,profile,health)
    assert set(charts).issubset({'health_status','sensor_histogram','sensor_trend'})
    assert 'health_status' in charts
    assert 'sensor_histogram' in charts
    assert 'sensor_trend' in charts
    assert 'height:210px' in charts['health_status']
    assert 'height:210px' in charts['sensor_histogram']


def test_health_and_weakness_detection_multiple_machines():
    df=industrial_dataframe()
    profile=detect_column_profile(df)
    health,note=calculate_dynamic_health(df,profile)
    weaknesses=detect_machine_weaknesses(df,profile)
    assert len(health)==3
    assert any(row['machine_name']=='Motor A' for row in health)
    assert any(row['status'] in {'Green','Yellow','Red'} for row in health)
    assert any(item['machine_name']=='Pump B' for item in weaknesses)
    assert all(item['reason'] and item['action'] and item['reference'] for item in weaknesses)
    assert 'Green >=75' in note


def test_chart_builder_omits_unavailable_charts():
    df=pd.DataFrame({'device_code':['A','B'],'readout':[12,14]})
    profile=detect_column_profile(df)
    charts=build_dashboard_charts(df,profile)
    assert set(charts).issubset({'health_status','sensor_histogram','sensor_trend'})
    assert 'sensor_histogram' in charts


def test_weakness_uses_timestamp_order_for_latest_reading():
    df=pd.DataFrame({
        'asset_code':['M1','M1','M1'],
        'asset_name':['Motor','Motor','Motor'],
        'timestamp':['2026-01-03','2026-01-01','2026-01-02'],
        'temperature_c':[60,150,70]
    })
    profile=detect_column_profile(df)
    weaknesses=detect_machine_weaknesses(df,profile)
    motor=[item for item in weaknesses if item['machine_id']=='M1']
    assert motor
    assert '60.00 °C' in motor[0]['actual']
