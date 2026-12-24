from .prediction_engine import risk_category as prediction_risk_category


def risk_category(probability):
    return prediction_risk_category(probability).title()
