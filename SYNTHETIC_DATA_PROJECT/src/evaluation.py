
import os
import json
import mlflow

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import ks_2samp
from scipy.spatial.distance import jensenshannon

from preprocess import preprocess_data

REAL_DATA_PATH = 'data/patients.csv'

CTGAN_DATA_PATH = 'outputs/synthetic_ctgan.csv'

TVAE_DATA_PATH = 'outputs/synthetic_tvae.csv'

RESULT_PATH = 'outputs/evaluation_results.json'

PLOT_DIR = 'outputs/plots'

def load_data(path):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f'File not found: {path}'
        )

    df = pd.read_csv(path)

    return df

def preprocess_real_data():

    raw_df = load_data(REAL_DATA_PATH)

    processed_df, cat_cols = preprocess_data(raw_df)

    return processed_df, cat_cols


def get_numerical_columns(df):

    numerical_columns = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

    return numerical_columns

def perform_ks_test(real_df,synthetic_df,numerical_columns):

    results = {}

    for col in numerical_columns:
        statistic, p_value = ks_2samp(real_df[col],synthetic_df[col])

        results[col] = {'KS Statistic':float(statistic),'P Value':float(p_value)}

    return results

def calculate_jsd(real_df,synthetic_df,numerical_columns):

    jsd_scores = {}

    for col in numerical_columns:

        real_hist, bins = np.histogram(real_df[col],bins=50,density=True)

        synthetic_hist, _ = np.histogram(synthetic_df[col],bins=bins,density=True)

        real_hist += 1e-10

        synthetic_hist += 1e-10

        jsd = jensenshannon(real_hist,synthetic_hist)

        jsd_scores[col] = float(jsd)

    return jsd_scores

def correlation_difference(real_df,synthetic_df,numerical_columns):

    real_corr = real_df[numerical_columns].corr()

    synthetic_corr = synthetic_df[numerical_columns].corr()

    difference = np.mean(np.abs(real_corr.values-synthetic_corr.values))

    return float(difference)

def privacy_risk_score(real_df,synthetic_df,numerical_columns):

    real_values = real_df[numerical_columns].values

    synthetic_values = synthetic_df[numerical_columns].values

    distances = []

    for i in range(len(real_values)):

        real_row = real_values[i]

        row_distance = np.linalg.norm(synthetic_values - real_row,axis=1)

        distances.append(np.min(row_distance))

    score = np.mean(distances)

    return float(score)

def plot_distributions(real_df,synthetic_df,model_name,numerical_columns):

    os.makedirs(PLOT_DIR,exist_ok=True)

    selected_columns = numerical_columns[:5]

    for col in selected_columns:
        plt.figure(figsize=(8, 5))
        sns.kdeplot(real_df[col],label='Real',fill=True)

        sns.kdeplot(synthetic_df[col],label='Synthetic',fill=True)

        plt.title(f'{model_name} - {col}')

        plt.legend()

        plt.tight_layout()

        plt.savefig(f'{PLOT_DIR}/{model_name}_{col}.png')

        plt.close()

def evaluate_model(real_df,synthetic_df,model_name,numerical_columns):

    print(f'\nEvaluating {model_name}\n')

    ks_results = perform_ks_test(real_df,synthetic_df,numerical_columns)

    jsd_results = calculate_jsd(real_df,synthetic_df,numerical_columns)

    corr_diff = correlation_difference(real_df,synthetic_df,numerical_columns)

    privacy_score = privacy_risk_score(real_df,synthetic_df,numerical_columns)

    plot_distributions(real_df,synthetic_df,model_name,numerical_columns)

    average_ks = np.mean([value ['KS Statistic'] for value in ks_results.values()])

    average_jsd = np.mean([value for value in jsd_results.values()])

    metrics = {
        'Average KS Statistic': float(average_ks),
        'Average JSD': float(average_jsd),
        'Correlation Difference': float(corr_diff),
        'Privacy Risk Score': float(privacy_score),
        'KS Test Results': ks_results,
        'JSD Results': jsd_results
    }

    return metrics

def save_results(results):

    os.makedirs('outputs',exist_ok=True)

    with open(RESULT_PATH,'w') as file:

        json.dump(results,file,indent=4)

    print(f'\nResults saved at: {RESULT_PATH}')

def log_metrics_to_mlflow(model_name,metrics):

    mlflow.set_experiment('Synthetic_Data_Evaluation')

    with mlflow.start_run(run_name=f'{model_name}_Evaluation'):

        mlflow.log_metric('Average_KS',metrics['Average KS Statistic'])

        mlflow.log_metric('Average_JSD',metrics['Average JSD'])

        mlflow.log_metric('Correlation_Difference',metrics['Correlation Difference'])

        mlflow.log_metric('Privacy_Risk_Score',metrics['Privacy Risk Score'])

        mlflow.log_artifact(RESULT_PATH)

def main():

    print('\nLoading and preprocessing real data\n')

    real_df, cat_cols = preprocess_real_data()

    print('\nLoading CTGAN synthetic data\n')

    ctgan_df = load_data(CTGAN_DATA_PATH)

    print('\nLoading TVAE synthetic data\n')

    tvae_df = load_data(TVAE_DATA_PATH)

    numerical_columns = get_numerical_columns(real_df)

    print(f'\nNumerical Columns: {numerical_columns}\n')

    print('\nEvaluating CTGAN\n')

    ctgan_metrics = evaluate_model(real_df,ctgan_df,'CTGAN',numerical_columns)

    print('\nEvaluating TVAE\n')

    tvae_metrics = evaluate_model(real_df,tvae_df,'TVAE',numerical_columns)

    final_results = {'CTGAN': ctgan_metrics,'TVAE': tvae_metrics}

    save_results(final_results)

    log_metrics_to_mlflow('CTGAN',ctgan_metrics)

    log_metrics_to_mlflow('TVAE',tvae_metrics)

    print('\nFINAL RESULTS\n')

    print(json.dumps(final_results,indent=4))

    print('\nMODEL COMPARISON\n')

    if (ctgan_metrics['Average KS Statistic'] < tvae_metrics['Average KS Statistic']):
        print('CTGAN performs better based on KS Test')
    else:
        print('TVAE performs better based on KS Test')

    if (ctgan_metrics['Average JSD'] < tvae_metrics['Average JSD']):
        print('CTGAN performs better based on JSD' )
    else:
        print('TVAE performs better based on JSD')

    if (ctgan_metrics['Correlation Difference'] < tvae_metrics['Correlation Difference']):
        print('CTGAN preserves correlations better')
    else:
        print('TVAE preserves correlations better')

if __name__ == '__main__':
    main()
