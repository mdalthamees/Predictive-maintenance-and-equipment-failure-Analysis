from .column_detection import detect_column_profile
from .maintenance_engine_v2 import maintenance_recommendations


def recommendations(df):
    profile=detect_column_profile(df)
    rows=maintenance_recommendations(df,profile,None,[])
    return [
        {
            'machine_id':row['machine_id'],
            'issue':'; '.join([row['inspection']]),
            'evidence':row['inspection'],
            'action':row['corrective_action'],
            'priority':row['priority'],
            'status':'Planned'
        }
        for row in rows if row['priority']!='Low'
    ]
