
def add_fraud_rules(df):
    df = df.copy()
    df['fraud_score'] = 0.0
    df['fraud_review_tier'] = 'low'
    return df
