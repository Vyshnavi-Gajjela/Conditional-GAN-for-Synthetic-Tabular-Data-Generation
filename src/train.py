import json
import random
import time
import hashlib
import tempfile

from pathlib import Path
from importlib.metadata import version

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split

from sdv.single_table import CTGANSynthesizer
from sdv.single_table import TVAESynthesizer
from sdv.metadata import Metadata

if __package__:

    from .preprocess import (
        preprocess_data,
        REFERENCE_DATE
    )

else:

    from preprocess import (
        preprocess_data,
        REFERENCE_DATE
    )


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / 'data' / 'patients.csv'

OUTPUT_DIR = PROJECT_ROOT / 'outputs'

RANDOM_STATE = 42

TEST_SIZE = 0.20

EPOCHS = 100

BATCH_SIZE = 500

ENABLE_GPU = False

TABLE_NAME = 'patients'


def set_random_seed():

    random.seed(RANDOM_STATE)

    np.random.seed(RANDOM_STATE)

    torch.manual_seed(RANDOM_STATE)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            RANDOM_STATE
        )


def write_json(data, path):

    with open(
        path,
        'w',
        encoding='utf-8'
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )


def calculate_file_hash(path):

    sha256 = hashlib.sha256()

    with open(path, 'rb') as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b''
        ):

            sha256.update(block)

    return sha256.hexdigest()


def load_and_split_data():

    if not DATA_PATH.is_file():

        raise FileNotFoundError(
            f'Dataset not found: {DATA_PATH}'
        )

    raw_df = pd.read_csv(DATA_PATH)

    if raw_df.empty:

        raise ValueError(
            'The original dataset is empty.'
        )

    original_rows = len(raw_df)

    # Remove exact duplicates before splitting.
    raw_df = raw_df.drop_duplicates().reset_index(
        drop=True
    )

    duplicates_removed = (
        original_rows - len(raw_df)
    )

    print(f'Original Dataset Shape: {raw_df.shape}')

    print(f'Duplicate Rows Removed: {duplicates_removed}')

    # Ensure one record per patient for this dataset.
    if 'Id' not in raw_df.columns:

        raise ValueError(
            'Patient identifier column Id is missing.'
        )

    patient_ids = raw_df['Id'].astype('string').str.strip()

    if patient_ids.isna().any() or patient_ids.eq('').any():

        raise ValueError(
            'Missing patient identifiers detected.'
        )

    if patient_ids.duplicated().any():

        raise ValueError(
            'Multiple records for the same patient detected. '
            'A patient-group-based split is required.'
        )

    # Derive survival status only for stratification.
    if 'DEATHDATE' not in raw_df.columns:

        raise ValueError(
            'DEATHDATE column is missing.'
        )

    death_dates = pd.to_datetime(
        raw_df['DEATHDATE'],
        errors='coerce'
    )

    survival_status = (
        death_dates.isna()
        | (death_dates > REFERENCE_DATE)
    )

    class_counts = survival_status.value_counts()

    stratify_values = None

    if len(class_counts) > 1 and class_counts.min() >= 2:

        stratify_values = survival_status

    # Split before fitting any preprocessing parameters.
    raw_train_df, raw_test_df = train_test_split(
        raw_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
        stratify=stratify_values
    )

    print(f'Raw Training Rows: {len(raw_train_df)}')

    print(f'Raw Test Rows: {len(raw_test_df)}')

    split_summary = {
        'Original Rows': int(original_rows),

        'Duplicates Removed': int(duplicates_removed),

        'Training Rows': int(len(raw_train_df)),

        'Test Rows': int(len(raw_test_df)),

        'Random State': RANDOM_STATE,

        'Test Size': TEST_SIZE,

        'Stratified by Survival Status':
            stratify_values is not None
    }

    return raw_train_df, raw_test_df, split_summary


def prepare_datasets(
    raw_train_df,
    raw_test_df
):

    print('\nFitting preprocessing on training data\n')

    train_df, cat_cols, state = preprocess_data(
        raw_train_df,
        return_state=True
    )

    print('\nApplying fitted preprocessing to test data\n')

    test_df, _ = preprocess_data(
        raw_test_df,
        state=state
    )

    if train_df.empty or test_df.empty:

        raise ValueError(
            'Training or test dataset is empty.'
        )

    if train_df.columns.tolist() != test_df.columns.tolist():

        raise ValueError(
            'Training and test schemas do not match.'
        )

    for col in cat_cols:

        train_df[col] = train_df[col].astype(str)

        test_df[col] = test_df[col].astype(str)

    print(f'Processed Training Shape: {train_df.shape}')

    print(f'Processed Test Shape: {test_df.shape}')

    print(f'Categorical Columns: {cat_cols}')

    return train_df, test_df, cat_cols, state


def configure_metadata(
    train_df,
    categorical_columns
):

    metadata = Metadata()

    metadata.add_table(
        table_name=TABLE_NAME
    )

    # Explicitly define the statistical type of each feature.
    for col in train_df.columns:

        if col in categorical_columns:

            sdtype = 'categorical'

        else:

            sdtype = 'numerical'

        metadata.add_column(
            table_name=TABLE_NAME,
            column_name=col,
            sdtype=sdtype
        )

    # Validate metadata and training data.
    metadata.validate()

    metadata.validate_table(
        data=train_df,
        table_name=TABLE_NAME
    )

    print('\nSDV metadata validated successfully.\n')

    return metadata


def save_preprocessing_artifacts(
    train_df,
    test_df,
    state,
    metadata,
    output_dir
):

    train_df.to_csv(
        output_dir / 'train_processed.csv',
        index=False
    )

    test_df.to_csv(
        output_dir / 'test_processed.csv',
        index=False
    )

    write_json(
        state,
        output_dir / 'preprocessing_state.json'
    )

    write_json(
        metadata.to_dict(),
        output_dir / 'sdv_metadata.json'
    )

    print('\nPreprocessing artifacts prepared successfully.\n')


def validate_model(
    model,
    model_name,
    train_df,
    categorical_columns
):

    print(f'\nValidating {model_name}\n')

    # Any sampling failure stops the training pipeline.
    sample_data = model.sample(
        num_rows=5
    )

    if len(sample_data) != 5:

        raise RuntimeError(
            f'{model_name} failed to generate '
            'the requested validation samples.'
        )

    if set(sample_data.columns) != set(train_df.columns):

        raise RuntimeError(
            f'{model_name} generated an invalid feature schema.'
        )

    if sample_data.isna().any().any():

        raise RuntimeError(
            f'{model_name} generated missing values.'
        )

    numerical_columns = [
        col for col in train_df.columns
        if col not in categorical_columns
    ]

    for col in numerical_columns:

        values = pd.to_numeric(
            sample_data[col],
            errors='coerce'
        )

        if not np.isfinite(values).all():

            raise RuntimeError(
                f'{model_name} generated invalid '
                f'numerical values in {col}.'
            )

    for col in categorical_columns:

        valid_categories = set(
            train_df[col].astype(str)
        )

        generated_categories = set(
            sample_data[col].astype(str)
        )

        if not generated_categories.issubset(valid_categories):

            raise RuntimeError(
                f'{model_name} generated unsupported '
                f'categories in {col}.'
            )

    print(f'{model_name} validation completed successfully.')

    return True


def log_loss_values(
    model,
    model_name,
    output_dir
):

    try:

        loss_values = model.get_loss_values()

    except (
        AttributeError,
        NotImplementedError
    ) as error:

        print(
            f'{model_name} loss history unavailable: {error}'
        )

        return

    if loss_values is None or loss_values.empty:

        print(
            f'{model_name} did not return loss history.'
        )

        return

    loss_values = loss_values.copy()

    loss_path = (
        output_dir /
        f'{model_name.lower()}_training_losses.csv'
    )

    loss_values.to_csv(
        loss_path,
        index=False
    )

    # Log the complete training loss history.
    mlflow.log_artifact(str(loss_path))

    epoch_column = next(
        (
            col for col in loss_values.columns
            if str(col).lower() == 'epoch'
        ),
        None
    )

    metric_columns = [
        col for col in loss_values.columns
        if str(col).lower() not in ['epoch', 'batch']
    ]

    for col in metric_columns:

        loss_values[col] = pd.to_numeric(
            loss_values[col],
            errors='coerce'
        )

    if epoch_column is not None:

        # TVAE may report multiple batches per epoch.
        epoch_losses = loss_values.groupby(
            epoch_column
        )[metric_columns].mean()

    else:

        epoch_losses = loss_values[
            metric_columns
        ]

    for epoch, row in epoch_losses.iterrows():

        for col in metric_columns:

            value = row[col]

            if pd.notna(value) and np.isfinite(value):

                metric_name = str(col).replace(
                    ' ',
                    '_'
                )

                mlflow.log_metric(
                    metric_name,
                    float(value),
                    step=int(epoch)
                )

    if not epoch_losses.empty:

        final_row = epoch_losses.iloc[-1]

        for col in metric_columns:

            value = final_row[col]

            if pd.notna(value) and np.isfinite(value):

                metric_name = str(col).replace(
                    ' ',
                    '_'
                )

                mlflow.log_metric(
                    f'Final_{metric_name}',
                    float(value)
                )


def get_library_versions():

    packages = [
        'sdv',
        'torch',
        'pandas',
        'numpy',
        'scikit-learn',
        'mlflow',
        'joblib'
    ]

    return {
        package: version(package)
        for package in packages
    }


def train_single_model(
    model_name,
    synthesizer_class,
    metadata,
    train_df,
    test_df,
    categorical_columns,
    output_dir,
    dataset_hash
):

    print(f'\n{"=" * 60}')

    print(f'TRAINING {model_name}')

    print(f'{"=" * 60}\n')

    set_random_seed()

    model_parameters = {
        'epochs': EPOCHS,
        'batch_size': BATCH_SIZE,
        'verbose': True,
        'enable_gpu': ENABLE_GPU,
        'enforce_min_max_values': True,
        'enforce_rounding': True
    }

    if model_name == 'CTGAN':

        model_parameters['pac'] = 10

        if BATCH_SIZE % 2 != 0 or BATCH_SIZE % 10 != 0:

            raise ValueError(
                'CTGAN batch size must be even '
                'and divisible by pac.'
            )

    mlflow.set_experiment(
        f'{model_name}_Experiment'
    )

    with mlflow.start_run(
        run_name=f'{model_name}_Run'
    ) as run:

        mlflow.log_params({
            'Model': model_name,

            'Epochs': EPOCHS,

            'Batch_Size': BATCH_SIZE,

            'Random_State': RANDOM_STATE,

            'Training_Rows': len(train_df),

            'Test_Rows': len(test_df),

            'Features': train_df.shape[1],

            'Categorical_Features':
                len(categorical_columns),

            'Test_Size': TEST_SIZE,

            'GPU_Enabled': ENABLE_GPU,

            'Dataset_SHA256': dataset_hash,

            'Enforce_Min_Max_Values': True,

            'Enforce_Rounding': True
        })

        if model_name == 'CTGAN':

            mlflow.log_param(
                'PAC',
                model_parameters['pac']
            )

        for package, package_version in (
            get_library_versions().items()
        ):

            mlflow.log_param(
                f'{package}_version',
                package_version
            )

        model = synthesizer_class(
            metadata=metadata,
            **model_parameters
        )

        start_time = time.perf_counter()

        # Train exclusively on the training partition.
        model.fit(train_df)

        training_time = (
            time.perf_counter() - start_time
        )

        mlflow.log_metric(
            'Training_Time_Seconds',
            training_time
        )

        validation_passed = validate_model(
            model,
            model_name,
            train_df,
            categorical_columns
        )

        mlflow.log_metric(
            'Validation_Passed',
            int(validation_passed)
        )

        model_path = (
            output_dir /
            f'{model_name.lower()}_model.pkl'
        )

        # Preserve compatibility with generator.py.
        joblib.dump(
            model,
            model_path
        )

        log_loss_values(
            model,
            model_name,
            output_dir
        )

        mlflow.log_artifact(str(model_path))

        mlflow.log_artifact(
            str(output_dir / 'sdv_metadata.json')
        )

        mlflow.log_artifact(
            str(output_dir / 'preprocessing_state.json')
        )

        mlflow.log_artifact(
            str(output_dir / 'split_summary.json')
        )

        print(
            f'\n{model_name} Training Time: '
            f'{training_time:.2f} seconds'
        )

        print(f'{model_name} training completed successfully.')

        return {
            'Model': model_name,

            'Epochs': EPOCHS,

            'Batch Size': BATCH_SIZE,

            'Training Time Seconds':
                float(training_time),

            'Validation Passed':
                bool(validation_passed),

            'MLflow Run ID': run.info.run_id,

            'Model Parameters': model_parameters
        }


def train_models():

    set_random_seed()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print('\nLoading and splitting dataset\n')

    raw_train_df, raw_test_df, split_summary = (
        load_and_split_data()
    )

    train_df, test_df, cat_cols, state = prepare_datasets(
        raw_train_df,
        raw_test_df
    )

    metadata = configure_metadata(
        train_df,
        cat_cols
    )

    dataset_hash = calculate_file_hash(
        DATA_PATH
    )

    split_summary['Processed Training Rows'] = int(
        len(train_df)
    )

    split_summary['Processed Test Rows'] = int(
        len(test_df)
    )

    split_summary['Features'] = int(
        train_df.shape[1]
    )

    with tempfile.TemporaryDirectory(
        dir=OUTPUT_DIR,
        prefix='training_'
    ) as temporary_directory:

        staging_dir = Path(temporary_directory)

        save_preprocessing_artifacts(
            train_df,
            test_df,
            state,
            metadata,
            staging_dir
        )

        write_json(
            split_summary,
            staging_dir / 'split_summary.json'
        )

        ctgan_info = train_single_model(
            model_name='CTGAN',

            synthesizer_class=CTGANSynthesizer,

            metadata=metadata,

            train_df=train_df,

            test_df=test_df,

            categorical_columns=cat_cols,

            output_dir=staging_dir,

            dataset_hash=dataset_hash
        )

        tvae_info = train_single_model(
            model_name='TVAE',

            synthesizer_class=TVAESynthesizer,

            metadata=metadata,

            train_df=train_df,

            test_df=test_df,

            categorical_columns=cat_cols,

            output_dir=staging_dir,

            dataset_hash=dataset_hash
        )

        training_summary = {
            'Random State': RANDOM_STATE,

            'Reference Date': str(
                REFERENCE_DATE.date()
            ),

            'Training Rows': int(len(train_df)),

            'Test Rows': int(len(test_df)),

            'Number of Features': int(train_df.shape[1]),

            'Categorical Columns': cat_cols,

            'Dataset SHA256': dataset_hash,

            'Library Versions': get_library_versions(),

            'CTGAN': ctgan_info,

            'TVAE': tvae_info
        }

        write_json(
            training_summary,
            staging_dir / 'training_summary.json'
        )

        # Publish new training artifacts only after
        # both models train and validate successfully.
        for artifact in sorted(staging_dir.iterdir()):

            destination = OUTPUT_DIR / artifact.name

            artifact.replace(destination)

            print(f'Saved: {destination.name}')


    print('Both models trained successfully.')

    print('Preprocessing and training artifacts saved.')



if __name__ == '__main__':
    train_models()