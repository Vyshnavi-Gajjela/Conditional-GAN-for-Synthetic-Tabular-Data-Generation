import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / 'outputs'

PREPROCESSING_STATE_PATH = OUTPUT_DIR / 'preprocessing_state.json'

TRAIN_DATA_PATH = OUTPUT_DIR / 'train_processed.csv'

CTGAN_MODEL_PATH = OUTPUT_DIR / 'ctgan_model.pkl'

TVAE_MODEL_PATH = OUTPUT_DIR / 'tvae_model.pkl'

CTGAN_OUTPUT_PATH = OUTPUT_DIR / 'synthetic_ctgan.csv'

TVAE_OUTPUT_PATH = OUTPUT_DIR / 'synthetic_tvae.csv'

RANDOM_STATE = 42

MAX_GENERATION_ATTEMPTS = 80

MAX_BATCH_SIZE = 5000

MAX_NO_PROGRESS_ATTEMPTS = 5


def load_generation_context():

    if not PREPROCESSING_STATE_PATH.is_file():
        raise FileNotFoundError(
            'Preprocessing state not found. Run train.py first.'
        )

    if not TRAIN_DATA_PATH.is_file():
        raise FileNotFoundError(
            'Training dataset not found. Run train.py first.'
        )

    with open(
        PREPROCESSING_STATE_PATH,
        'r',
        encoding='utf-8'
    ) as file:
        state = json.load(file)

    categorical_columns = state['categorical_columns']

    train_df = pd.read_csv(
        TRAIN_DATA_PATH,
        dtype={
            col: 'string'
            for col in categorical_columns
        },
        keep_default_na=False
    )

    if train_df.empty:
        raise ValueError('Training dataset is empty.')

    if set(train_df.columns) != set(state['columns']):
        raise ValueError(
            'Training dataset does not match preprocessing schema.'
        )

    train_df = train_df[state['columns']].copy()

    for col in categorical_columns:

        train_df[col] = (
            train_df[col]
            .astype('string')
            .str.strip()
        )

        if train_df[col].isna().any() or train_df[col].eq('').any():
            raise ValueError(
                f'Invalid training categorical values: {col}'
            )

        train_df[col] = train_df[col].astype(str)

    numerical_columns = [
        col for col in state['columns']
        if col not in categorical_columns
    ]

    for col in numerical_columns:

        train_df[col] = pd.to_numeric(
            train_df[col],
            errors='coerce'
        )

        if not np.isfinite(train_df[col]).all():
            raise ValueError(
                f'Invalid training numerical values: {col}'
            )

    return state, train_df


def load_model(model_path):

    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f'Model not found: {model_path}'
        )

    # Load only trusted model artifacts from this project.
    model = joblib.load(model_path)

    print(f'Model loaded successfully: {model_path}')

    return model


def validate_conditions(
    conditions,
    train_df,
    state
):

    if conditions is None:
        return {}

    if not isinstance(conditions, dict):
        raise ValueError('Conditions must be a dictionary.')

    validated_conditions = {}

    for col, value in conditions.items():

        if col not in state['categorical_columns']:
            raise ValueError(
                f'Unsupported conditional feature: {col}'
            )

        value = str(value).strip()

        allowed_values = set(
            train_df[col].astype(str)
        )

        if value not in allowed_values:
            raise ValueError(
                f'Condition {col}={value} '
                'was not observed in training data.'
            )

        validated_conditions[col] = value

    # Prevent unsupported combinations of conditions.
    matching_rows = train_df.copy()

    for col, value in validated_conditions.items():

        matching_rows = matching_rows[
            matching_rows[col].astype(str) == value
        ]

    if matching_rows.empty:
        raise ValueError(
            'The requested combination of conditions '
            'was not observed in training data.'
        )

    return validated_conditions


def clean_generated_data(
    synthetic_df,
    state,
    train_df,
    conditions=None,
    enforce_geography=True
):

    expected_columns = state['columns']

    categorical_columns = state['categorical_columns']

    synthetic_df = synthetic_df.copy()

    if set(synthetic_df.columns) != set(expected_columns):

        raise ValueError(
            'Generated dataset does not match the trained schema.'
        )

    synthetic_df = synthetic_df[
        expected_columns
    ].copy()

    numerical_columns = [
        col for col in expected_columns
        if col not in categorical_columns
    ]

    # Validate numerical values.
    for col in numerical_columns:

        synthetic_df[col] = pd.to_numeric(
            synthetic_df[col],
            errors='coerce'
        )

        synthetic_df[col] = synthetic_df[col].replace(
            [np.inf, -np.inf],
            np.nan
        )

    # Validate categorical values.
    for col in categorical_columns:

        synthetic_df[col] = (
            synthetic_df[col]
            .astype('string')
            .str.strip()
            .replace('', pd.NA)
        )

    # Do not impute invalid generated records.
    synthetic_df = synthetic_df.dropna().copy()

    for col in categorical_columns:

        synthetic_df[col] = synthetic_df[col].astype(str)

        allowed_values = set(
            train_df[col].astype(str)
        )

        synthetic_df = synthetic_df[
            synthetic_df[col].isin(allowed_values)
        ]

    # Validate age.
    if 'AGE' in synthetic_df.columns:

        synthetic_df = synthetic_df[
            synthetic_df['AGE'].between(0, 125)
        ].copy()

        synthetic_df['AGE'] = (
            synthetic_df['AGE']
            .round()
            .astype(int)
        )

    # Validate healthcare expenses.
    for col in [
        'HEALTHCARE_EXPENSES',
        'HEALTHCARE_COVERAGE'
    ]:

        if col in synthetic_df.columns:

            synthetic_df = synthetic_df[
                synthetic_df[col] >= 0
            ]

    # Validate geographical coordinate ranges.
    if 'LAT' in synthetic_df.columns:

        synthetic_df = synthetic_df[
            synthetic_df['LAT'].between(-90, 90)
        ]

    if 'LON' in synthetic_df.columns:

        synthetic_df = synthetic_df[
            synthetic_df['LON'].between(-180, 180)
        ]

    # Validate survival status.
    if 'IS_ALIVE' in synthetic_df.columns:

        synthetic_df = synthetic_df[
            synthetic_df['IS_ALIVE'].isin([
                'Alive',
                'Deceased'
            ])
        ]

    # Retain city-county combinations seen in training.
    geo_columns = ['CITY', 'COUNTY']

    if enforce_geography and all(
        col in synthetic_df.columns
        and col in train_df.columns
        for col in geo_columns
    ):

        valid_pairs = pd.MultiIndex.from_frame(
            train_df[geo_columns]
        )

        generated_pairs = pd.MultiIndex.from_frame(
            synthetic_df[geo_columns]
        )

        synthetic_df = synthetic_df[
            generated_pairs.isin(valid_pairs)
        ]

    # Confirm that generated rows satisfy requested conditions.
    if conditions:

        for col, value in conditions.items():

            synthetic_df = synthetic_df[
                synthetic_df[col] == value
            ]

    synthetic_df = synthetic_df.drop_duplicates()

    return synthetic_df.reset_index(drop=True)


def sample_batch(model, batch_size, conditions):

    if not conditions:

        return model.sample(
            num_rows=batch_size
        )

    from sdv.sampling import Condition

    condition = Condition(
        num_rows=batch_size,
        column_values=conditions
    )

    return model.sample_from_conditions(
        conditions=[condition],
        max_tries_per_batch=20
    )


def generate_synthetic_data(
    model,
    num_samples,
    state,
    train_df,
    conditions=None,
    max_attempts=MAX_GENERATION_ATTEMPTS,
    enforce_geography=True
):

    if (
        not isinstance(num_samples, (int, np.integer))
        or isinstance(num_samples, bool)
        or num_samples <= 0
    ):
        raise ValueError(
            'Number of samples must be a positive integer.'
        )

    if max_attempts <= 0:
        raise ValueError(
            'Maximum attempts must be greater than zero.'
        )

    conditions = validate_conditions(
        conditions,
        train_df,
        state
    )

    print(f'\nGenerating {num_samples} synthetic samples\n')

    if conditions:
        print(f'Conditions: {conditions}')

    final_df = pd.DataFrame()

    total_candidates = 0

    no_progress_attempts = 0

    for attempt in range(1, max_attempts + 1):

        previous_count = len(final_df)

        remaining_samples = num_samples - previous_count

        if remaining_samples <= 0:
            break

        # Oversample to compensate for rejected records.
        batch_size = min(
            MAX_BATCH_SIZE,
            max(20, remaining_samples * 2)
        )

        synthetic_df = sample_batch(
            model,
            batch_size,
            conditions
        )

        total_candidates += len(synthetic_df)

        synthetic_df = clean_generated_data(
            synthetic_df,
            state,
            train_df,
            conditions=conditions,
            enforce_geography=enforce_geography
        )

        final_df = pd.concat(
            [final_df, synthetic_df],
            ignore_index=True
        )

        final_df = final_df.drop_duplicates().reset_index(
            drop=True
        )

        current_count = len(final_df)

        print(
            f'Attempt {attempt}: '
            f'{min(current_count, num_samples)}/{num_samples} '
            'valid samples'
        )

        if current_count >= num_samples:
            break

        if current_count == previous_count:

            no_progress_attempts += 1

        else:

            no_progress_attempts = 0

        if no_progress_attempts >= MAX_NO_PROGRESS_ATTEMPTS:

            raise RuntimeError(
                'Synthetic generation stopped because '
                'no new valid records were produced.'
            )

    if len(final_df) < num_samples:

        raise RuntimeError(
            f'Generated only {len(final_df)} valid unique records '
            f'out of {num_samples} requested after {max_attempts} attempts.'
        )

    final_df = final_df.iloc[
        :num_samples
    ][state['columns']].reset_index(drop=True)

    print('\nSynthetic data generation completed.')

    print(f'Total candidate rows sampled: {total_candidates}')

    print(f'Final generated rows: {len(final_df)}')

    return final_df


def save_synthetic_data(df, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Write to a temporary file before replacing the output.
    temporary_path = output_path.with_suffix('.csv.tmp')

    df.to_csv(
        temporary_path,
        index=False
    )

    temporary_path.replace(output_path)

    print(f'Synthetic data saved at: {output_path}')


def main():

    np.random.seed(RANDOM_STATE)

    print('\nLoading fitted preprocessing state\n')

    state, train_df = load_generation_context()

    # Generate the same number of records as the training set.
    num_samples = len(train_df)

    print(f'Training Dataset Shape: {train_df.shape}')

    print(f'Number of Synthetic Samples: {num_samples}')

    print('\nGenerating CTGAN data\n')

    ctgan_model = load_model(CTGAN_MODEL_PATH)

    synthetic_ctgan = generate_synthetic_data(
        ctgan_model,
        num_samples,
        state,
        train_df
    )

    print('\nGenerating TVAE data\n')

    tvae_model = load_model(TVAE_MODEL_PATH)

    synthetic_tvae = generate_synthetic_data(
        tvae_model,
        num_samples,
        state,
        train_df
    )

    # Save outputs only after both generation stages succeed.
    save_synthetic_data(
        synthetic_ctgan,
        CTGAN_OUTPUT_PATH
    )

    save_synthetic_data(
        synthetic_tvae,
        TVAE_OUTPUT_PATH
    )

    print(f'CTGAN Synthetic Shape: {synthetic_ctgan.shape}')

    print(f'TVAE Synthetic Shape: {synthetic_tvae.shape}')

    print('\nBoth synthetic datasets generated successfully.')


if __name__ == '__main__':
    main()