
import os
import json

import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import pairwise_distances

from preprocess import preprocess_data

REAL_DATA_PATH='data/patients.csv'

CTGAN_DATA_PATH='outputs/synthetic_ctgan.csv'

TVAE_DATA_PATH='outputs/synthetic_tvae.csv'

RESULT_PATH='outputs/privacy_results.json'

def load_data(path):

    if not os.path.exists(path):
        raise FileNotFoundError(f'File not found: {path}')

    df=pd.read_csv(path)

    return df

def preprocess_real_data():

    raw_df=load_data(REAL_DATA_PATH)
    processed_df,cat_cols = preprocess_data(raw_df)

    return processed_df

def encode_data(df):

    df=df.copy()
    encoders={}

    for col in df.columns:

        if df[col].dtype=='object':
            le=LabelEncoder()
            df[col]=le.fit_transform(df[col].astype(str))
            encoders[col]=le

    return df

def align_columns(real_df,synthetic_df):

    synthetic_df=synthetic_df[real_df.columns]

    return synthetic_df

def compute_min_distances(real_df,synthetic_df):

    distances=pairwise_distances(real_df,synthetic_df,metric='euclidean')
    min_distances=distances.min(axis=1)

    return min_distances

def privacy_risk(real_df,synthetic_df):

    real_encoded=encode_data(real_df)
    synthetic_encoded=encode_data(synthetic_df)
    synthetic_encoded=align_columns(real_encoded,synthetic_encoded)
    min_distances=compute_min_distances(real_encoded,synthetic_encoded)
    average_distance=np.mean(min_distances)

    return float(average_distance)

def interpret_score(score):

    if score < 0.5:
        return 'HIGH PRIVACY RISK (data too similar)'

    elif score < 1.5:
        return 'MODERATE PRIVACY RISK'

    else:
        return 'LOW PRIVACY RISK (safe)'

def evaluate_privacy(real_df,synthetic_df,model_name):

    print(f'\nEvaluating Privacy for {model_name}\n')

    score=privacy_risk(real_df,synthetic_df)

    interpretation=interpret_score(score)

    print(f'Average Distance: {score:.4f}')

    print(interpretation)

    results={
        'Privacy Score':float(score),
        'Interpretation':interpretation
    }

    return results

def save_results(results):

    os.makedirs('outputs',exist_ok=True)

    with open(RESULT_PATH,'w') as file:

        json.dump(results,file,indent=4)

    print(f'\nResults saved at: {RESULT_PATH}')

def main():

    print('\nLoading Real Dataset\n')

    real_df=preprocess_real_data()

    print('\nLoading CTGAN Synthetic Dataset\n')

    ctgan_df=load_data(CTGAN_DATA_PATH)

    print('\nLoading TVAE Synthetic Dataset\n')

    tvae_df=load_data(TVAE_DATA_PATH)

    ctgan_results=evaluate_privacy(real_df,ctgan_df,'CTGAN')

    tvae_results=evaluate_privacy(real_df,tvae_df,'TVAE')

    final_results={
        'CTGAN': ctgan_results,
        'TVAE':tvae_results
    }

    save_results(final_results)

    print(json.dumps(final_results,indent=4))

    print('\nPrivacy Evaluation Completed.\n')

if __name__=='__main__':
    main()
