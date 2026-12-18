from .analytics_engine import health_table

def calculate_health(df):
    # Defensible binary health proxy only when a failure label is present.
    rows=health_table(df)
    return rows, 'Health proxy: 100 for machines with no labelled failure in the supplied records; 0 when any failure label is present. This is not a degradation score.'
