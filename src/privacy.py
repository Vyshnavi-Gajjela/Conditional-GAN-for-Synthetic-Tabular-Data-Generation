import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

if __package__:

    from .evaluation import (
        load_data,
        load_preprocessing_state
    )

else:

    from evaluation import (
        load_data,
        load_preprocessing_state
    )


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / 'outputs'

TRAIN_DATA_PATH = OUTPUT_DIR / 'train_processed.csv'

TEST_DATA_PATH = OUTPUT_DIR / 'test_processed.csv'

CTGAN_DATA_PATH = OUTPUT_DIR / 'synthetic_ctgan.csv'

TVAE_DATA_PATH = OUTPUT_DIR / 'synthetic_tvae.csv'

RESULT_PATH = OUTPUT_DIR / 'privacy_results.json'

DISTANCE_BATCH_SIZE = 256


def fit_distance_encoder(
    train_df,
    comparison_datasets,
    state
):

    categorical_columns = state['categorical_columns']

    numerical_columns = [
        col for col in state['columns']
        if col not in categorical_columns
    ]

    scaler = None

    # Fit numerical scaling only on training data.
    if numerical_columns:

        scaler = StandardScaler()

        scaler.fit(
            train_df[numerical_columns].to_numpy(
                dtype=float
            )
        )

    category_mappings = {}

    # Build one shared categorical vocabulary for
    # training, held-out and synthetic records.
    for col in categorical_columns:

        combined_values = pd.concat(
            [
                train_df[col].astype(str),
                *[
                    df[col].astype(str)
                    for df in comparison_datasets
                ]
            ],
            ignore_index=True
        )

        categories = sorted(
            combined_values.unique().tolist()
        )

        category_mappings[col] = {
            category: index
            for index, category in enumerate(categories)
        }

    encoder = {
        'numerical_columns': numerical_columns,
        'categorical_columns': categorical_columns,
        'category_mappings': category_mappings,
        'scaler': scaler,
        'feature_count': len(state['columns'])
    }

    return encoder


def encode_data(df, encoder):

    numerical_columns = encoder['numerical_columns']

    categorical_columns = encoder['categorical_columns']

    blocks = []

    # Standardized numerical attributes.
    if numerical_columns:

        numerical_values = encoder['scaler'].transform(
            df[numerical_columns].to_numpy(dtype=float)
        )

        blocks.append(
            csr_matrix(numerical_values)
        )

    # Sparse one-hot encoding of categorical attributes.
    for col in categorical_columns:

        mapping = encoder['category_mappings'][col]

        encoded_values = df[col].astype(str).map(mapping)

        if encoded_values.isna().any():

            raise ValueError(
                f'Unrecognized category in {col}'
            )

        row_indices = np.arange(len(df))

        column_indices = encoded_values.to_numpy(
            dtype=int
        )

        # Scaling by 1/sqrt(2) makes a categorical
        # mismatch contribute one squared distance unit.
        values = np.full(
            len(df),
            1.0 / np.sqrt(2.0),
            dtype=float
        )

        categorical_matrix = csr_matrix(
            (
                values,
                (row_indices, column_indices)
            ),
            shape=(
                len(df),
                len(mapping)
            )
        )

        blocks.append(categorical_matrix)

    if not blocks:
        raise ValueError(
            'No features available for privacy evaluation.'
        )

    encoded_matrix = hstack(
        blocks,
        format='csr'
    )

    # Normalize the aggregate distance by feature count.
    encoded_matrix = encoded_matrix / np.sqrt(
        encoder['feature_count']
    )

    return encoded_matrix.tocsr()


def build_nearest_neighbor_index(
    encoded_train_data
):

    if encoded_train_data.shape[0] == 0:

        raise ValueError(
            'Training dataset is empty.'
        )

    nearest_neighbors = NearestNeighbors(
        n_neighbors=1,
        algorithm='brute',
        metric='euclidean',
        n_jobs=1
    )

    nearest_neighbors.fit(
        encoded_train_data
    )

    return nearest_neighbors


def compute_min_distances(
    nearest_neighbors,
    encoded_query_data,
    batch_size=DISTANCE_BATCH_SIZE
):

    if encoded_query_data.shape[0] == 0:

        raise ValueError(
            'Query dataset is empty.'
        )

    if batch_size <= 0:

        raise ValueError(
            'Distance batch size must be positive.'
        )

    total_rows = encoded_query_data.shape[0]

    min_distances = []

    # Process batches to avoid allocating the full
    # query-by-training pairwise distance matrix.
    for start in range(
        0,
        total_rows,
        batch_size
    ):

        end = min(
            start + batch_size,
            total_rows
        )

        batch = encoded_query_data[start:end]

        distances, _ = nearest_neighbors.kneighbors(
            batch,
            n_neighbors=1,
            return_distance=True
        )

        min_distances.extend(
            distances[:, 0]
        )

        print(
            f'Calculated distances: {end}/{total_rows}'
        )

    min_distances = np.asarray(
        min_distances,
        dtype=float
    )

    if not np.isfinite(min_distances).all():

        raise ValueError(
            'Non-finite nearest-neighbor distances detected.'
        )

    return min_distances


def exact_duplicate_score(
    train_df,
    query_df,
    columns
):

    if query_df.empty:

        raise ValueError(
            'Cannot calculate duplicate percentage '
            'for an empty dataset.'
        )

    train_records = pd.MultiIndex.from_frame(
        train_df[columns]
    )

    query_records = pd.MultiIndex.from_frame(
        query_df[columns]
    )

    # Count query rows matching any training row.
    matching_records = query_records.isin(
        train_records
    )

    duplicate_count = int(
        matching_records.sum()
    )

    duplicate_percentage = (
        duplicate_count / len(query_df)
    ) * 100

    return {
        'Exact Duplicate Count': duplicate_count,

        'Exact Duplicate Percentage':
            float(duplicate_percentage)
    }


def summarize_distances(distances):

    if len(distances) == 0:

        raise ValueError(
            'Cannot summarize an empty distance array.'
        )

    return {
        'Average Distance':
            float(np.mean(distances)),

        'Minimum Distance':
            float(np.min(distances)),

        'Median Distance':
            float(np.median(distances)),

        'Maximum Distance':
            float(np.max(distances)),

        '5th Percentile Distance':
            float(np.percentile(distances, 5)),

        '95th Percentile Distance':
            float(np.percentile(distances, 95))
    }


def calculate_privacy_metrics(
    train_df,
    query_df,
    encoder,
    nearest_neighbors,
    columns
):

    encoded_query_data = encode_data(
        query_df,
        encoder
    )

    min_distances = compute_min_distances(
        nearest_neighbors,
        encoded_query_data
    )

    metrics = summarize_distances(
        min_distances
    )

    duplicate_metrics = exact_duplicate_score(
        train_df,
        query_df,
        columns
    )

    metrics.update(duplicate_metrics)

    metrics['Reference Rows'] = int(
        len(train_df)
    )

    metrics['Evaluated Rows'] = int(
        len(query_df)
    )

    return metrics, min_distances


def interpret_score(
    metrics,
    baseline_metrics
):

    duplicate_percentage = metrics[
        'Exact Duplicate Percentage'
    ]

    below_baseline_percentage = metrics[
        'Percentage Below Baseline 5th Percentile'
    ]

    synthetic_median = metrics[
        'Median Distance'
    ]

    baseline_median = baseline_metrics[
        'Median Distance'
    ]

    observations = [
        f'{duplicate_percentage:.2f}% of synthetic records '
        'exactly match a training record.'
    ]

    observations.append(
        f'{below_baseline_percentage:.2f}% of synthetic records '
        'are closer to training data than the held-out baseline '
        '5th percentile distance.'
    )

    if synthetic_median < baseline_median:

        observations.append(
            'The synthetic median distance is lower '
            'than the held-out baseline median.'
        )

    elif synthetic_median > baseline_median:

        observations.append(
            'The synthetic median distance is higher '
            'than the held-out baseline median.'
        )

    else:

        observations.append(
            'The synthetic and held-out median '
            'distances are equal.'
        )

    observations.append(
        'These metrics are exploratory similarity indicators. '
        'They do not establish anonymity, differential privacy '
        'or protection against membership inference attacks.'
    )

    return ' '.join(observations)


def evaluate_privacy(
    train_df,
    synthetic_df,
    model_name,
    encoder,
    nearest_neighbors,
    baseline_metrics,
    columns
):

    print(f'\nEvaluating Privacy for {model_name}\n')

    metrics, distances = calculate_privacy_metrics(
        train_df,
        synthetic_df,
        encoder,
        nearest_neighbors,
        columns
    )

    baseline_threshold = baseline_metrics[
        '5th Percentile Distance'
    ]

    below_baseline_percentage = (
        np.mean(distances < baseline_threshold)
        * 100
    )

    metrics[
        'Percentage Below Baseline 5th Percentile'
    ] = float(below_baseline_percentage)

    interpretation = interpret_score(
        metrics,
        baseline_metrics
    )

    print(
        f"Average Distance: "
        f"{metrics['Average Distance']:.4f}"
    )

    print(
        f"Minimum Distance: "
        f"{metrics['Minimum Distance']:.4f}"
    )

    print(
        f"Median Distance: "
        f"{metrics['Median Distance']:.4f}"
    )

    print(
        f"Maximum Distance: "
        f"{metrics['Maximum Distance']:.4f}"
    )

    print(
        f"Exact Duplicate Percentage: "
        f"{metrics['Exact Duplicate Percentage']:.4f}%"
    )

    print(
        f"Percentage Below Baseline 5th Percentile: "
        f"{below_baseline_percentage:.4f}%"
    )

    print(f'\nInterpretation: {interpretation}\n')

    return {
        'Privacy Metrics': metrics,

        'Baseline Metrics': baseline_metrics,

        'Distance Direction':
            'Synthetic to nearest training record',

        'Distance Method':
            'Normalized mixed-feature Euclidean distance',

        'Interpretation': interpretation
    }


def save_results(results):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        RESULT_PATH,
        'w',
        encoding='utf-8'
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False
        )

    print(f'\nPrivacy results saved at: {RESULT_PATH}')


def log_metrics_to_mlflow(
    model_name,
    results
):

    mlflow.set_experiment(
        'Synthetic_Data_Privacy_Evaluation'
    )

    with mlflow.start_run(
        run_name=f'{model_name}_Privacy'
    ):

        mlflow.log_param(
            'Model',
            model_name
        )

        mlflow.log_param(
            'Distance_Direction',
            'Synthetic_to_Training'
        )

        mlflow.log_param(
            'Distance_Method',
            'Normalized_Mixed_Feature_Euclidean'
        )

        mlflow.log_param(
            'Baseline',
            'Held_out_Test_to_Training'
        )

        metrics = results[
            'Privacy Metrics'
        ]

        baseline_metrics = results[
            'Baseline Metrics'
        ]

        for key, value in metrics.items():

            if isinstance(value, (int, float)):

                metric_name = key.replace(' ', '_')

                mlflow.log_metric(
                    f'Synthetic_{metric_name}',
                    float(value)
                )

        for key, value in baseline_metrics.items():

            if isinstance(value, (int, float)):

                metric_name = key.replace(' ', '_')

                mlflow.log_metric(
                    f'Baseline_{metric_name}',
                    float(value)
                )

        mlflow.log_artifact(
            str(RESULT_PATH)
        )


def main():

    print('\nLoading fitted preprocessing state\n')

    state = load_preprocessing_state()

    print('\nLoading training and held-out datasets\n')

    train_df = load_data(
        TRAIN_DATA_PATH,
        state
    )

    test_df = load_data(
        TEST_DATA_PATH,
        state
    )

    print('\nLoading generated synthetic datasets\n')

    ctgan_df = load_data(
        CTGAN_DATA_PATH,
        state
    )

    tvae_df = load_data(
        TVAE_DATA_PATH,
        state
    )

    columns = state['columns']

    print(f'Training Dataset Shape: {train_df.shape}')

    print(f'Test Dataset Shape: {test_df.shape}')

    print(f'CTGAN Dataset Shape: {ctgan_df.shape}')

    print(f'TVAE Dataset Shape: {tvae_df.shape}')

    print('\nPreparing consistent distance encoding\n')

    encoder = fit_distance_encoder(
        train_df,
        [
            test_df,
            ctgan_df,
            tvae_df
        ],
        state
    )

    encoded_train_data = encode_data(
        train_df,
        encoder
    )

    print('\nBuilding nearest-neighbor index\n')

    nearest_neighbors = build_nearest_neighbor_index(
        encoded_train_data
    )

    print('\nCalculating held-out privacy baseline\n')

    baseline_metrics, _ = calculate_privacy_metrics(
        train_df,
        test_df,
        encoder,
        nearest_neighbors,
        columns
    )

    print('\nHeld-out Baseline Metrics\n')

    print(
        json.dumps(
            baseline_metrics,
            indent=4
        )
    )

    models = {
        'CTGAN': ctgan_df,
        'TVAE': tvae_df
    }

    final_results = {}

    for model_name, synthetic_df in models.items():

        final_results[model_name] = evaluate_privacy(
            train_df,
            synthetic_df,
            model_name,
            encoder,
            nearest_neighbors,
            baseline_metrics,
            columns
        )

    save_results(final_results)

    for model_name, results in final_results.items():

        log_metrics_to_mlflow(
            model_name,
            results
        )

    print('\nFINAL PRIVACY EVALUATION RESULTS\n')

    print(
        json.dumps(
            final_results,
            indent=4,
            allow_nan=False
        )
    )

    print('\nPrivacy evaluation completed successfully.')


if __name__ == '__main__':
    main()