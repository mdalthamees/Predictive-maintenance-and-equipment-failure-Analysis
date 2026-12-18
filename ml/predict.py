def risk_category(probability):
    if probability>=.85: return 'Critical Risk'
    if probability>=.65: return 'High Risk'
    if probability>=.35: return 'Medium Risk'
    return 'Low Risk'
