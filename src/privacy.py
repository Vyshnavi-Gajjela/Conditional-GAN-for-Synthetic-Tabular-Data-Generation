import os
import json

import numpy as np
import pandas as pd

from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from preprocess import preprocess_data

REAL_DATA_PATH = 'data/patients.csv'

CTGAN_DATA_PATH = 'outputs/synthetic_ctgan.csv'

TVAE_DATA_PATH = 'outputs/synthetic_tvae.csv'

RESULT_PATH = 'outputs/privacy_results.json'

def load_data(path):

    if not os.path.exists(path):
        raise FileNotFoundError(f'File not found: {path}')

    df = pd.read_csv(path)
    return df

def preprocess_real_data():
    raw_df = load_data(REAL_DATA_PATH)
    processed_df, cat_cols = preprocess_data(raw_df)
    return processed_df

def encode_data(df):
    df = df.copy()
    df = pd.get_dummies(df,drop_first=False)
    return df

def align_columns(real_df,synthetic_df):

    synthetic_df = synthetic_df.reindex(
        columns=real_df.columns,
        fill_value=0
    )

    return synthetic_df

def scale_data(real_df,synthetic_df):
    scaler = StandardScaler()
    real_scaled = scaler.fit_transform(real_df)
    synthetic_scaled = scaler.transform(synthetic_df)
    return real_scaled, synthetic_scaled

def compute_min_distances(real_df,synthetic_df):

    distances = pairwise_distances(
        real_df,
        synthetic_df,
        metric='euclidean'
    )

    min_distances = distances.min(axis=1)
    return min_distances

def exact_duplicate_score(real_df,synthetic_df):

    merged = real_df.merge(
        synthetic_df,
        how='inner'
    )

    duplicate_count = len(merged)
    
    duplicate_percentage = (
        duplicate_count / len(real_df)
    ) * 100

    return float(duplicate_percentage)

def privacy_risk(real_df,synthetic_df):

    real_encoded = encode_data(real_df)
    synthetic_encoded = encode_data(synthetic_df)

    synthetic_encoded = align_columns(
        real_encoded,
        synthetic_encoded
    )

    real_scaled, synthetic_scaled = scale_data(
        real_encoded,
        synthetic_encoded
    )

    min_distances = compute_min_distances(
        real_scaled,
        synthetic_scaled
    )

    average_distance = np.mean(min_distances)
    minimum_distance = np.min(min_distances)
    maximum_distance = np.max(min_distances)
    median_distance = np.median(min_distances)

    duplicate_percentage = exact_duplicate_score(
        real_df,
        synthetic_df
    )

    return {
        'Average Distance': float(average_distance),
        'Minimum Distance': float(minimum_distance),
        'Median Distance': float(median_distance),
        'Maximum Distance': float(maximum_distance),
        'Exact Duplicate Percentage': float(duplicate_percentage)
    }

def interpret_score(score):

    average_distance = score['Average Distance']
    duplicate_percentage = score['Exact Duplicate Percentage']

    if duplicate_percentage > 5:
        return 'HIGH PRIVACY RISK (many duplicate records found)'

    elif average_distance < 1:
        return 'MODERATE PRIVACY RISK'

    else:
        return 'LOW PRIVACY RISK (safe)'

def evaluate_privacy(real_df,synthetic_df,model_name):

    print(f'\nEvaluating Privacy for {model_name}\n')
    score = privacy_risk(real_df,synthetic_df)
    interpretation = interpret_score(score)
    print(f"Average Distance: {score['Average Distance']:.4f}")
    print(f"Minimum Distance: {score['Minimum Distance']:.4f}")
    print(f"Median Distance: {score['Median Distance']:.4f}")
    print(f"Maximum Distance: {score['Maximum Distance']:.4f}")
    print(f"Exact Duplicate Percentage: {score['Exact Duplicate Percentage']:.4f}%")
    print(interpretation)

    results = {
        'Privacy Metrics': score,
        'Interpretation': interpretation
    }

    return results

def save_results(results):

    os.makedirs('outputs',exist_ok=True)

    with open(RESULT_PATH,'w') as file:
        json.dump(results,file,indent=4)

    print(f'\nResults saved at: {RESULT_PATH}')

def main():

    print('\nLoading Real Dataset\n')
    real_df = preprocess_real_data()
    print('\nLoading CTGAN Synthetic Dataset\n')
    ctgan_df = load_data(CTGAN_DATA_PATH)

    print('\nLoading TVAE Synthetic Dataset\n')
    tvae_df = load_data(TVAE_DATA_PATH)
    
    ctgan_results = evaluate_privacy(
        real_df,
        ctgan_df,
        'CTGAN'
    )

    tvae_results = evaluate_privacy(
        real_df,
        tvae_df,
        'TVAE'
    )

    final_results = {
        'CTGAN': ctgan_results,
        'TVAE': tvae_results
    }

    save_results(final_results)
    print(json.dumps(final_results,indent=4))
    print('\nPrivacy Evaluation Completed.\n')

if __name__ == '__main__':
    main()