import pandas as pd
from services.equipment_health import calculate_health

def test_health_proxy():
 rows,note=calculate_health(pd.DataFrame({'machine_id':['a','a','b'],'machine_failure':[0,1,0]}))
 assert rows[0]['health_score']==0 and rows[1]['health_score']==100 and 'proxy' in note
