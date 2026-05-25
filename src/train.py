import os
import time
import joblib
import mlflow
import numpy as np
import pandas as pd
import torch

from sdv.single_table import CTGANSynthesizer
from sdv.single_table import TVAESynthesizer
from sdv.metadata import SingleTableMetadata

from preprocess import preprocess_data

DATA_PATH = 'data/patients.csv'

np.random.seed(42)
torch.manual_seed(42)

def configure_metadata(metadata,cat_cols):

    for col in cat_cols:
        metadata.update_column(
            column_name=col,
            sdtype='categorical'
        )

    return metadata

def log_loss_values(model):
    
    try:
        loss_values = model.get_loss_values()
        if loss_values is not None and len(loss_values) > 0:
            final_row = loss_values.iloc[-1]
            for column in loss_values.columns:
                if column.lower() != 'epoch':
                    value = final_row[column]
                    if pd.notnull(value):
                        mlflow.log_metric(
                            column.replace(' ','_'),
                            float(value)
                        )

    except Exception as e:
        print(f'Loss values not available: {e}')

def validate_model(model,model_name):

    try:
        sample_data = model.sample(5)
        print(f'\n{model_name} validation sample generated successfully\n')
        print(sample_data.head())

    except Exception as e:
        print(f'\n{model_name} validation failed: {e}\n')

def train_models():

    os.makedirs('outputs',exist_ok=True)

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

    metadata = configure_metadata(metadata,cat_cols)

    print('\nTraining CTGAN\n')

    mlflow.set_experiment('CTGAN_Experiment')

    with mlflow.start_run(run_name='CTGAN_Run'):
        start_time = time.time()

        ctgan = CTGANSynthesizer(
            metadata=metadata,
            epochs=100,
            batch_size=500,
            verbose=True
        )

        ctgan.fit(df)
        training_time = time.time() - start_time
        validate_model(ctgan,'CTGAN')
        joblib.dump(ctgan,'outputs/ctgan_model.pkl')
        mlflow.log_param('Model','CTGAN')
        mlflow.log_param('Epochs',100)
        mlflow.log_param('Batch_Size',500)
        mlflow.log_param('Rows',df.shape[0])
        mlflow.log_param('Columns',df.shape[1])
        mlflow.log_param('Categorical_Columns',len(cat_cols))
        mlflow.log_metric('Training_Time_Seconds',training_time)
        log_loss_values(ctgan)
        mlflow.log_artifact('outputs/ctgan_model.pkl')
        print('\nCTGAN Training Completed\n')

    print('\nTraining TVAE\n')

    mlflow.set_experiment('TVAE_Experiment')

    with mlflow.start_run(run_name='TVAE_Run'):
        start_time = time.time()

        tvae = TVAESynthesizer(
            metadata=metadata,
            epochs=100,
            batch_size=500,
            verbose=True
        )

        tvae.fit(df)
        
        training_time = time.time() - start_time

        validate_model(tvae,'TVAE')

        joblib.dump(tvae,'outputs/tvae_model.pkl')

        mlflow.log_param('Model','TVAE')

        mlflow.log_param('Epochs',100)

        mlflow.log_param('Batch_Size',500)

        mlflow.log_param('Rows',df.shape[0])

        mlflow.log_param('Columns',df.shape[1])

        mlflow.log_param('Categorical_Columns',len(cat_cols))

        mlflow.log_metric('Training_Time_Seconds',training_time)

        log_loss_values(tvae)

        mlflow.log_artifact('outputs/tvae_model.pkl')

        print('\nTVAE Training Completed\n')

    print('\nBoth Models Trained Successfully\n')

if __name__ == '__main__':

    train_models()