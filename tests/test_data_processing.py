import pandas as pd
from services.data_validator import validate_data
from services.data_cleaner import clean_data

def test_validation_and_cleaning():
 df=pd.DataFrame({'machine_id':['a','a',None],'temperature':[10,None,12]})
 v=validate_data(df); assert v['rows']==3 and v['missing_cells']==2
 out,log=clean_data(df); assert len(out)==3 and out['temperature'].isna().sum()==0 and log
