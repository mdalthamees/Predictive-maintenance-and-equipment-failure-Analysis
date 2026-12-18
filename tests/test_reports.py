import pytest
pytest.importorskip('flask')
from app import create_app

def test_report_downloads():
 c=create_app({'TESTING':True}).test_client()
 assert c.get('/reports/pdf').status_code==200
 assert c.get('/reports/excel').status_code==200
