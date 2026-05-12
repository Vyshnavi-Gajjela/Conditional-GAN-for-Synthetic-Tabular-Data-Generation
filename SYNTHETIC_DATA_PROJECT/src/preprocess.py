
import pandas as pd
import numpy as np

def preprocess_data(df):

    df = df.copy()

    drop_cols = ['Id','SSN','DRIVERS','PASSPORT','FIRST','LAST','MAIDEN']

    df = df.drop(columns=[col for col in drop_cols if col in df.columns],errors='ignore')

    df['BIRTHDATE'] = pd.to_datetime(df['BIRTHDATE'],errors='coerce')

    df['DEATHDATE'] = pd.to_datetime(df['DEATHDATE'],errors='coerce')

    df['AGE'] = (pd.Timestamp.now() -df['BIRTHDATE']).dt.days // 365

    df['IS_ALIVE'] = df['DEATHDATE'].isna().astype(int)

    df = df.drop( columns=['BIRTHDATE','DEATHDATE'],errors='ignore')

    drop_high_card = ['ADDRESS','ZIP']

    df = df.drop( columns=[col for col in drop_high_card if col in df.columns],errors='ignore')

    num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

    cat_cols = df.select_dtypes(include=['object']).columns.tolist()

    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    df = df.drop_duplicates()

    num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

    for col in num_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df[col] = np.clip(
            df[col],
            lower,
            upper
        )


    for col in df.columns:
        if df[col].nunique() <= 1:
            df = df.drop(
                columns=[col]
            )
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()

    df = df.reset_index(drop=True)

    return df, cat_cols
