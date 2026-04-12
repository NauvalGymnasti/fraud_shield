import pandas as pd

print("Preprocessing module loaded.")
def feature_engineering(df):
    df = df.copy()

    df['is_transfer'] = (df['type'] == 'TRANSFER').astype(int)
    df['is_cash_out'] = (df['type'] == 'CASH_OUT').astype(int)

    df['error_balance_orig'] = df['oldbalanceOrg'] - df['newbalanceOrig'] - df['amount']
    df['error_balance_dest'] = df['newbalanceDest'] - df['oldbalanceDest'] - df['amount']

    return df


def preprocess_input(df, features):
    df = feature_engineering(df)

    # Drop unused columns
    drop_cols = ['nameOrig', 'nameDest']
    df = df.drop(columns=[col for col in drop_cols if col in df], errors='ignore')

    # Encoding
    df = pd.get_dummies(df)

    # Align columns
    for col in features:
        if col not in df:
            df[col] = 0

    df = df[features]

    return df