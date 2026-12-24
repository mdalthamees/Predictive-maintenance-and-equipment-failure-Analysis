from io import BytesIO
import pandas as pd
import xlwt
from app import create_app


def test_dataset_explorer_upload_filter_and_exports():
    app=create_app({'TESTING':True})
    client=app.test_client()
    response=client.post('/analytics',data={
        'dataset':(BytesIO(b'machine_id,machine_name,reading_time,temperature_c,status\n'
                          b'M1,Motor A,2026-01-01,65,normal\n'
                          b'M1,Motor A,2026-01-02,68,normal\n'
                          b'M2,Pump B,2026-01-01,72,fault\n'),'plant.csv'),
        'cleaning_options_submitted':'1',
        'remove_duplicates':'on',
        'fill_numeric':'on',
        'fill_categorical':'on',
        'parse_dates':'on'
    },content_type='multipart/form-data')
    assert response.status_code==200

    explorer=client.get('/dataset-explorer')
    assert explorer.status_code==200
    assert b'Dataset Explorer' in explorer.data
    assert b'Dataset preview' in explorer.data
    assert b'Motor A' in explorer.data

    filtered=client.get('/dataset-explorer?machine=M2')
    assert filtered.status_code==200
    assert b'<td>M1</td>' not in filtered.data
    assert b'Pump B' in filtered.data

    csv=client.get('/dataset-explorer?machine=M2&export=csv')
    assert csv.status_code==200
    assert b'temperature_c' in csv.data

    excel=client.get('/dataset-explorer?export=xlsx')
    assert excel.status_code==200
    assert excel.mimetype=='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'


def test_model_performance_page_and_unsupervised_mode():
    app=create_app({'TESTING':True})
    client=app.test_client()
    rows=b''.join((
        f'U{i%3},Unit {chr(65+i%3)},2026-01-{(i%28)+1:02d},{2+i%4/10},{4+i%3/10}\n'.encode()
        for i in range(30)
    ))
    upload=client.post('/analytics',data={
        'dataset':(BytesIO(b'equipment_code,equipment_name,observed_at,vibration_mm_s,pressure_bar\n'+rows),'devices.csv'),
        'cleaning_options_submitted':'1'
    },content_type='multipart/form-data')
    assert upload.status_code==200

    response=client.post('/model-performance',data={'target':''})
    assert response.status_code==200
    assert b'Model Performance' in response.data
    assert b'Anomaly evaluation' in response.data
    assert b'No classification accuracy' in response.data


def test_excel_uploads_xlsx_and_xls_and_one_machine():
    app=create_app({'TESTING':True})
    client=app.test_client()
    frame=pd.DataFrame({
        'asset_identifier':['Single-1','Single-1','Single-1'],
        'asset_name':['Single Motor','Single Motor','Single Motor'],
        'event_time':['2026-01-03','2026-01-01','2026-01-02'],
        'temperature_c':[70,80,150],
        'failure_flag':[0,0,1]
    })

    xlsx=BytesIO()
    frame.to_excel(xlsx,index=False,engine='openpyxl')
    response=client.post('/analytics',data={
        'dataset':(BytesIO(xlsx.getvalue()),'single.xlsx'),
        'cleaning_options_submitted':'1'
    },content_type='multipart/form-data')
    assert response.status_code==200
    assert b'single.xlsx' in response.data
    assert b'Single Motor' in response.data

    xls=BytesIO()
    workbook=xlwt.Workbook()
    sheet=workbook.add_sheet('Sheet1')
    for column_index,column in enumerate(frame.columns):
        sheet.write(0,column_index,column)
    for row_index,row in enumerate(frame.itertuples(index=False),start=1):
        for column_index,value in enumerate(row):
            sheet.write(row_index,column_index,value)
    workbook.save(xls)
    response=client.post('/analytics',data={
        'dataset':(BytesIO(xls.getvalue()),'single.xls'),
        'cleaning_options_submitted':'1'
    },content_type='multipart/form-data')
    assert response.status_code==200
    assert b'single.xls' in response.data


def test_new_dataset_replacement_clears_previous_preview_values():
    app=create_app({'TESTING':True})
    client=app.test_client()
    first=client.post('/analytics',data={
        'dataset':(BytesIO(b'machine_id,machine_name,vibration_mm_s\nM1,Motor One,2.0\n'),'first.csv'),
        'cleaning_options_submitted':'1'
    },content_type='multipart/form-data')
    assert first.status_code==200
    assert b'Motor One' in first.data

    second=client.post('/analytics',data={
        'dataset':(BytesIO(b'asset_code,asset_title,pressure_bar\nP9,Pump Nine,5.2\n'),'second.csv'),
        'cleaning_options_submitted':'1'
    },content_type='multipart/form-data')
    assert second.status_code==200
    assert b'Pump Nine' in second.data
    assert b'Motor One' not in second.data
