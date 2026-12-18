from .data_loader import detect_columns

def recommendations(df):
    m=detect_columns(df.columns); out=[]
    if 'machine_id' not in m: return out
    for mid,g in df.groupby(m['machine_id']):
        evidence=[]; action='Routine condition inspection'; priority='Low'
        if 'machine_failure' in m and (g[m['machine_failure']].astype(str).str.lower().isin(['1','true','yes'])).any():
            evidence.append('A failure label is present in the supplied records.'); action='Review failure event and inspect machine before return to service'; priority='Critical'
        for key,limit in [('vibration',None),('tool_wear',None),('air_temperature',None),('process_temperature',None)]:
            if key in m:
                vals=__import__('pandas').to_numeric(g[m[key]],errors='coerce').dropna()
                if len(vals)>4 and vals.iloc[-1] > vals.quantile(.95):
                    evidence.append(f"{m[key]} latest reading is above this machine's 95th percentile in the uploaded data.")
                    if priority=='Low': priority='Medium'
                    action='Inspect sensor trend and verify operating conditions'
        if evidence:
            out.append({'machine_id':str(mid),'issue':'; '.join(evidence),'evidence':' '.join(evidence),'action':action,'priority':priority,'status':'Planned'})
    return out
