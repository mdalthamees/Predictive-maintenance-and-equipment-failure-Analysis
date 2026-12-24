import pytest
from io import BytesIO
pytest.importorskip('flask')
from app import create_app
from pptx import Presentation

def test_report_downloads():
 c=create_app({'TESTING':True}).test_client()
 pdf=c.get('/reports/pdf')
 assert pdf.status_code==200
 assert pdf.mimetype=='application/pdf'
 assert pdf.data.startswith(b'%PDF')
 assert c.get('/reports/excel').status_code==200

def test_powerpoint_report_download_and_integrity():
 c=create_app({'TESTING':True}).test_client()
 response=c.post('/reports/powerpoint',data={
  'report_type':'Complete Project Report',
  'machine':''
 })
 assert response.status_code==200
 assert response.mimetype=='application/vnd.openxmlformats-officedocument.presentationml.presentation'
 assert response.data[:4]==b'PK\x03\x04'
 ppt=Presentation(BytesIO(response.data))
 assert len(ppt.slides)==10
 titles=['Project Title','Dataset Overview','Machine Health Analysis','Sensor Analysis',
         'Machine Performance','Failure Prediction','Weakness Detection',
         'Smart Alert Analysis','Maintenance Recommendations','Conclusion']
 text='\n'.join(shape.text for slide in ppt.slides for shape in slide.shapes if hasattr(shape,'text_frame'))
 for title in titles:
  assert title in text
 assert sum(shape.has_chart for slide in ppt.slides for shape in slide.shapes)>=3
