import os
import joblib
import numpy as np
import pandas as pd

from preprocess import preprocess_data

DATA_PATH = 'data/patients.csv'

CTGAN_MODEL_PATH = 'outputs/ctgan_model.pkl'

TVAE_MODEL_PATH = 'outputs/tvae_model.pkl'

CTGAN_OUTPUT_PATH = 'outputs/synthetic_ctgan.csv'

TVAE_OUTPUT_PATH = 'outputs/synthetic_tvae.csv'

np.random.seed(42)

def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Model not found at {model_path}')

    model = joblib.load(model_path)
    print(f'Model loaded successfully: {model_path}')
    return model

def generate_synthetic_data(model,num_samples,reference_columns):

    print(f'\nGenerating {num_samples} synthetic samples\n')
    final_df = pd.DataFrame()

    while len(final_df) < num_samples:
        remaining_samples = num_samples - len(final_df)
        synthetic_df = model.sample(remaining_samples)
        synthetic_df = synthetic_df[reference_columns]
        synthetic_df = synthetic_df.dropna()

        if 'AGE' in synthetic_df.columns:
            synthetic_df = synthetic_df[synthetic_df['AGE'] >= 0]
            synthetic_df['AGE'] = synthetic_df['AGE'].round().astype(int)

        synthetic_df = synthetic_df.drop_duplicates()
        final_df = pd.concat([final_df,synthetic_df],ignore_index=True)
        final_df = final_df.drop_duplicates().reset_index(drop=True)

    final_df = final_df.iloc[:num_samples].reset_index(drop=True)

    print('Synthetic data generation completed')
    print(f'Final Generated Rows: {len(final_df)}')
    return final_df

def save_synthetic_data(df,output_path):

    os.makedirs(os.path.dirname(output_path),exist_ok=True)
    df.to_csv(output_path,index=False)
    print(f'Synthetic data saved at: {output_path}')

def main():
    print('\nLoading original dataset\n')
    raw_df = pd.read_csv(DATA_PATH)
    processed_df, _ = preprocess_data(raw_df)
    num_samples = len(processed_df)
    print(f'\nNumber of synthetic samples: {num_samples}\n')
    reference_columns = processed_df.columns.tolist()
    
    print('\nCTGAN\n')
    ctgan_model = load_model(CTGAN_MODEL_PATH)
    
    synthetic_ctgan = generate_synthetic_data(
        ctgan_model,
        num_samples,
        reference_columns
    )

    save_synthetic_data(synthetic_ctgan,CTGAN_OUTPUT_PATH)
    print(f'CTGAN Synthetic Shape: {synthetic_ctgan.shape}')
    print('\nCTGAN generation completed\n')

    print('\nTVAE\n')
    tvae_model = load_model(TVAE_MODEL_PATH)

    synthetic_tvae = generate_synthetic_data(
        tvae_model,
        num_samples,
        reference_columns
    )

    save_synthetic_data(synthetic_tvae,TVAE_OUTPUT_PATH)
    print(f'TVAE Synthetic Shape: {synthetic_tvae.shape}')
    print('\nTVAE generation completed\n')
    print('\nBoth synthetic datasets are generated.\n')

if __name__ == '__main__':

    main()