import pandas as pd
from services.maintenance_engine import recommendations

def test_recommendations():
 rows=recommendations(pd.DataFrame({'machine_id':['a','a'],'machine_failure':[0,1]}))
 assert rows and rows[0]['priority']=='Critical'
