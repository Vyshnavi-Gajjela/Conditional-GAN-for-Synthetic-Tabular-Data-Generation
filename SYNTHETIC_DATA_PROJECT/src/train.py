
import os
import joblib
import pandas as pd
import mlflow

from sdv.single_table import CTGANSynthesizer
from sdv.single_table import TVAESynthesizer
from sdv.metadata import SingleTableMetadata

from preprocess import preprocess_data

DATA_PATH = 'data/patients.csv'

def train_models():

    os.makedirs(
        'outputs',
        exist_ok=True
    )

    print('\nLoading Dataset\n')

    raw_df = pd.read_csv(DATA_PATH)

    print('\nPreprocessing Dataset\n')

    df, cat_cols = preprocess_data(raw_df)

    print(f'Processed Dataset Shape: {df.shape}')

    print(f'Categorical Columns: {cat_cols}')

    for col in cat_cols:
        df[col] = df[col].astype(str)

    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(df)

    print('\nTraining CTGAN\n')

    mlflow.set_experiment('CTGAN_Experiment')

    with mlflow.start_run(
        run_name='CTGAN_Run'
    ):

        ctgan = CTGANSynthesizer(
            metadata=metadata,
            epochs=300,
            batch_size=500,
            verbose=True
        )

        ctgan.fit(df)

        joblib.dump( ctgan,'outputs/ctgan_model.pkl')

        mlflow.log_param('Model','CTGAN')

        mlflow.log_param('Epochs',300)

        mlflow.log_param('Batch Size',500)

        mlflow.log_param('Rows',df.shape[0])

        mlflow.log_param('Columns',df.shape[1])

        mlflow.log_metric('Categorical Columns',len(cat_cols))

        mlflow.log_artifact('outputs/ctgan_model.pkl')

        print('\nCTGAN Training Completed\n')

    print('\nTraining TVAE\n')

    mlflow.set_experiment('TVAE_Experiment')

    with mlflow.start_run(
        run_name='TVAE_Run'
    ):

        tvae = TVAESynthesizer(
            metadata=metadata,
            epochs=300,
            batch_size=500,
            verbose=True
        )

        tvae.fit(df)

        joblib.dump(tvae,'outputs/tvae_model.pkl')

        mlflow.log_param('Model','TVAE')

        mlflow.log_param('Epochs',300)

        mlflow.log_param('Batch Size',500)

        mlflow.log_param('Rows',df.shape[0])

        mlflow.log_param('Columns',df.shape[1])

        mlflow.log_metric('Categorical Columns',len(cat_cols) )

        mlflow.log_artifact('outputs/tvae_model.pkl')

        print('\nTVAE Training Completed\n')

    print('\nBoth Models Trained Successfully\n')

if __name__ == '__main__':
    train_models()
