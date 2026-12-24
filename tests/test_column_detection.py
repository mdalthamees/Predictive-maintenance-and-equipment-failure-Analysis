import pandas as pd
from services.column_detection import (
    detect_column_profile,
    apply_manual_mapping,
    get_unique_machines,
    filter_by_machine
)


def test_detect_motor_dataset_columns_and_machines():
    df=pd.DataFrame({
        'equipment_identifier':['motor-1','motor-1','motor-2'],
        'industrial_motor_name':['East Motor','East Motor','West Motor'],
        'reading_timestamp':['2026-01-01','2026-01-02','2026-01-03'],
        'bearing_temperature_c':[71.2,72.1,69.5],
        'current_load_a':[12.1,13.0,11.4],
        'maintenance_state':['normal','normal','fault']
    })
    profile=detect_column_profile(df)
    assert profile['machine_id']=='equipment_identifier'
    assert profile['machine_name']=='industrial_motor_name'
    assert profile['timestamp']=='reading_timestamp'
    assert profile['failure_target']=='maintenance_state'
    assert set(profile['sensor_columns'])=={'bearing_temperature_c','current_load_a'}
    machines=get_unique_machines(df,profile)
    assert len(machines)==2
    assert filter_by_machine(df,profile,'motor-2').shape[0]==1


def test_detect_second_dataset_with_different_conventions():
    df=pd.DataFrame({
        'asset_tag':['Pump-A','Pump-A','Pump-B','Pump-C'],
        'pump_model':['P100','P100','P250','P500'],
        'observed_at':['2026-02-01','2026-02-02','2026-02-03','2026-02-04'],
        'hydraulic_pressure':[120,118,132,125],
        'oil_viscosity':[42,41,44,43],
        'fault_label':[0,0,1,0]
    })
    profile=detect_column_profile(df)
    assert profile['machine_id']=='asset_tag'
    assert profile['machine_name']=='pump_model'
    assert profile['timestamp']=='observed_at'
    assert profile['failure_target']=='fault_label'
    assert set(profile['sensor_columns'])=={'hydraulic_pressure','oil_viscosity'}


def test_manual_mapping_overrides_uncertain_detection():
    df=pd.DataFrame({
        'UnitRef':['U1','U2'],
        'MachineDescription':['Conveyor','Press'],
        'EventTime':['2026-01-01','2026-01-02'],
        'PressureValue':[10,12],
        'Status':['OK','FAIL']
    })
    automatic=detect_column_profile(df)
    manual=apply_manual_mapping(df,automatic,{
        'machine_id':'UnitRef',
        'machine_name':'MachineDescription',
        'timestamp':'EventTime',
        'failure_target':'Status',
        'sensor_columns':['PressureValue']
    })
    assert manual['machine_id']=='UnitRef'
    assert manual['sensor_columns']==['PressureValue']
