
import os
import joblib
import pandas as pd

from preprocess import preprocess_data

DATA_PATH = 'data/patients.csv'

CTGAN_MODEL_PATH = 'outputs/ctgan_model.pkl'

TVAE_MODEL_PATH = 'outputs/tvae_model.pkl'

CTGAN_OUTPUT_PATH = 'outputs/synthetic_ctgan.csv'

TVAE_OUTPUT_PATH = 'outputs/synthetic_tvae.csv'

def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Model not found at {model_path}')

    model = joblib.load(model_path)

    print(f'Model loaded successfully: {model_path}')

    return model

def generate_synthetic_data(model,num_samples):

    print(f'\nGenerating {num_samples} synthetic samples\n')

    synthetic_df = model.sample(num_samples)

    print('Synthetic data generation completed')

    return synthetic_df

def save_synthetic_data(df,output_path):

    os.makedirs(os.path.dirname(output_path),exist_ok=True)

    df.to_csv(output_path,index=False)

    print(f'Synthetic data saved at: {output_path}')

def main():

    print('\nLoading original dataset\n')

    raw_df = pd.read_csv(DATA_PATH)

    processed_df, _ = preprocess_data(raw_df)

    num_samples = len(processed_df)

    print(
        f'\nNumber of synthetic samples: {num_samples}\n'
    )

    print('\nCTGAN\n')

    ctgan_model = load_model(CTGAN_MODEL_PATH)

    synthetic_ctgan = generate_synthetic_data(ctgan_model,num_samples)

    synthetic_ctgan = synthetic_ctgan.drop_duplicates()

    synthetic_ctgan = synthetic_ctgan.reset_index(drop=True)

    save_synthetic_data(synthetic_ctgan,CTGAN_OUTPUT_PATH)

    print(f'CTGAN Synthetic Shape: {synthetic_ctgan.shape}')

    print('\nCTGAN generation completed\n')

    print('\nTVAE\n')

    tvae_model = load_model(TVAE_MODEL_PATH)

    synthetic_tvae = generate_synthetic_data(tvae_model,num_samples)

    synthetic_tvae = synthetic_tvae.drop_duplicates()

    synthetic_tvae = synthetic_tvae.reset_index(drop=True)

    save_synthetic_data(synthetic_tvae,TVAE_OUTPUT_PATH)

    print(f'TVAE Synthetic Shape: {synthetic_tvae.shape}')

    print('\nTVAE generation completed\n')

    print('\nAll synthetic datasets are generated.\n')

if __name__ == '__main__':

    main()
