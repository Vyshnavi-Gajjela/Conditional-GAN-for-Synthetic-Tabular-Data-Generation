import pandas as pd
import numpy as np

def preprocess_data(df):

    df = df.copy()

    drop_cols = ['Id','SSN','DRIVERS','PASSPORT','FIRST','LAST','MAIDEN','PREFIX']

    df = df.drop(columns=[col for col in drop_cols if col in df.columns],errors='ignore')

    df['BIRTHDATE'] = pd.to_datetime(df['BIRTHDATE'],errors='coerce')

    df['DEATHDATE'] = pd.to_datetime(df['DEATHDATE'],errors='coerce')

    reference_date = pd.Timestamp('2024-01-01')

    df['AGE'] = (reference_date - df['BIRTHDATE']).dt.days // 365

    df['IS_ALIVE'] = df['DEATHDATE'].isna().astype(str)

    df = df.drop(columns=['BIRTHDATE','DEATHDATE'],errors='ignore')

    drop_high_card = ['ADDRESS','ZIP']

    df = df.drop(columns=[col for col in drop_high_card if col in df.columns],errors='ignore')

    num_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()

    cat_cols = df.select_dtypes(include=['object']).columns.tolist()

    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    for col in cat_cols:
        if not df[col].mode().empty:
            df[col] = df[col].fillna(df[col].mode()[0])

    threshold = 10

    for col in cat_cols:
        counts = df[col].value_counts()
        rare = counts[counts < threshold].index
        df[col] = df[col].replace(rare,'OTHER')

    df = df.drop_duplicates()

    num_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()

    exclude_clip = ['HEALTHCARE_EXPENSES','HEALTHCARE_COVERAGE','LAT','LON']

    for col in num_cols:

        if col in exclude_clip:
            continue

        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df[col] = np.clip(df[col],lower,upper)

    for col in df.columns:
        if df[col].nunique() <= 1:
            df = df.drop(columns=[col])

    cat_cols = df.select_dtypes(include=['object']).columns.tolist()

    for col in cat_cols:
        df[col] = df[col].astype(str)

    df = df.reset_index(drop=True)

    return df, cat_cols