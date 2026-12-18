import pytest
pytest.importorskip('flask')
from app import create_app

def test_all_pages():
 app=create_app({'TESTING':True}); c=app.test_client()
 for path in ['/','/equipment','/prediction','/maintenance','/anomalies','/analytics','/reports']:
  r=c.get(path); assert r.status_code==200, path
