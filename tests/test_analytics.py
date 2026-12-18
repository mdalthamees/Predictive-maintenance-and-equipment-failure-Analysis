import pandas as pd
from services.analytics_engine import analytics_summary

def test_summary():
 s=analytics_summary(pd.DataFrame({'machine_id':['a','b','a'],'machine_failure':[0,1,0]}))
 assert s['total_equipment']==2 and s['failure_records']==1 and s['failure_rate']==33.33
