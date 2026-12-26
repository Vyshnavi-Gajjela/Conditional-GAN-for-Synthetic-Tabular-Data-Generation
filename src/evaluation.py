import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from scipy.stats import ks_2samp
from scipy.spatial.distance import jensenshannon


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / 'outputs'

PREPROCESSING_STATE_PATH = OUTPUT_DIR / 'preprocessing_state.json'

TRAIN_DATA_PATH = OUTPUT_DIR / 'train_processed.csv'

TEST_DATA_PATH = OUTPUT_DIR / 'test_processed.csv'

CTGAN_DATA_PATH = OUTPUT_DIR / 'synthetic_ctgan.csv'

TVAE_DATA_PATH = OUTPUT_DIR / 'synthetic_tvae.csv'

RESULT_PATH = OUTPUT_DIR / 'evaluation_results.json'

PLOT_DIR = OUTPUT_DIR / 'plots'


def load_preprocessing_state():

    if not PREPROCESSING_STATE_PATH.is_file():
        raise FileNotFoundError(
            'Preprocessing state not found. Run train.py first.'
        )

    with open(
        PREPROCESSING_STATE_PATH,
        'r',
        encoding='utf-8'
    ) as file:
        return json.load(file)


def load_data(path, state):

    if not path.is_file():
        raise FileNotFoundError(f'File not found: {path}')

    categorical_columns = state['categorical_columns']

    df = pd.read_csv(
        path,
        dtype={
            col: 'string'
            for col in categorical_columns
        },
        keep_default_na=False
    )

    if df.empty:
        raise ValueError(f'Empty dataset: {path}')

    expected_columns = state['columns']

    missing_columns = set(expected_columns) - set(df.columns)

    extra_columns = set(df.columns) - set(expected_columns)

    if missing_columns or extra_columns:
        raise ValueError(
            f'Schema mismatch in {path.name}. '
            f'Missing columns: {missing_columns}. '
            f'Unexpected columns: {extra_columns}.'
        )

    # Maintain consistent feature ordering.
    df = df[expected_columns].copy()

    numerical_columns = [
        col for col in expected_columns
        if col not in categorical_columns
    ]

    for col in numerical_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors='coerce'
        )

        df[col] = df[col].replace(
            [np.inf, -np.inf],
            np.nan
        )

        if df[col].isna().any():
            raise ValueError(
                f'Invalid numerical values in {path.name}: {col}'
            )

    for col in categorical_columns:

        df[col] = df[col].astype('string').str.strip()

        if df[col].isna().any() or df[col].eq('').any():
            raise ValueError(
                f'Missing categorical values in {path.name}: {col}'
            )

        df[col] = df[col].astype(str)

    if 'IS_ALIVE' in df.columns:

        valid_statuses = {'Alive', 'Deceased'}

        if not set(df['IS_ALIVE']).issubset(valid_statuses):
            raise ValueError(
                f'Invalid IS_ALIVE values in {path.name}. '
                'Regenerate the dataset using updated preprocessing.'
            )

    return df


def mean_score(values):

    values = [
        float(value)
        for value in values
        if value is not None and np.isfinite(value)
    ]

    if not values:
        return None

    return float(np.mean(values))


def perform_ks_test(
    real_df,
    synthetic_df,
    numerical_columns
):

    results = {}

    for col in numerical_columns:

        statistic, p_value = ks_2samp(
            real_df[col],
            synthetic_df[col]
        )

        results[col] = {
            'KS Statistic': float(statistic),
            'P Value': float(p_value)
        }

    return results


def calculate_jsd(
    real_df,
    synthetic_df,
    numerical_columns
):

    jsd_scores = {}

    for col in numerical_columns:

        real_values = real_df[col].to_numpy(dtype=float)

        synthetic_values = synthetic_df[col].to_numpy(
            dtype=float
        )

        combined_values = np.concatenate([
            real_values,
            synthetic_values
        ])

        # Identical constant distributions.
        if combined_values.min() == combined_values.max():

            jsd_scores[col] = 0.0

            continue

        number_of_bins = min(
            50,
            max(2, len(np.unique(combined_values)))
        )

        # Use common histogram boundaries for both datasets.
        bin_edges = np.histogram_bin_edges(
            combined_values,
            bins=number_of_bins
        )

        real_hist, _ = np.histogram(
            real_values,
            bins=bin_edges
        )

        synthetic_hist, _ = np.histogram(
            synthetic_values,
            bins=bin_edges
        )

        real_probabilities = real_hist / real_hist.sum()

        synthetic_probabilities = (
            synthetic_hist / synthetic_hist.sum()
        )

        # SciPy returns Jensen-Shannon distance.
        js_distance = jensenshannon(
            real_probabilities,
            synthetic_probabilities,
            base=2
        )

        # Square the distance to obtain divergence.
        js_divergence = js_distance ** 2

        jsd_scores[col] = float(js_divergence)

    return jsd_scores


def correlation_difference(
    real_df,
    synthetic_df,
    numerical_columns
):

    if len(numerical_columns) < 2:

        return {
            'Difference': None,
            'Valid Pairs': 0,
            'Total Pairs': 0
        }

    real_corr = real_df[numerical_columns].corr()

    synthetic_corr = synthetic_df[numerical_columns].corr()

    real_values = real_corr.to_numpy()

    synthetic_values = synthetic_corr.to_numpy()

    # Compare unique feature pairs only.
    pair_mask = np.triu(
        np.ones(real_values.shape, dtype=bool),
        k=1
    )

    # Constant columns can have undefined correlations.
    valid_mask = (
        pair_mask
        & np.isfinite(real_values)
        & np.isfinite(synthetic_values)
    )

    differences = np.abs(
        real_values - synthetic_values
    )[valid_mask]

    return {
        'Difference': mean_score(differences),
        'Valid Pairs': int(valid_mask.sum()),
        'Total Pairs': int(pair_mask.sum())
    }


def categorical_distribution_difference(
    real_df,
    synthetic_df,
    categorical_columns
):

    results = {}

    for col in categorical_columns:

        real_dist = (
            real_df[col]
            .astype(str)
            .value_counts(normalize=True)
        )

        synthetic_dist = (
            synthetic_df[col]
            .astype(str)
            .value_counts(normalize=True)
        )

        combined_categories = real_dist.index.union(
            synthetic_dist.index
        )

        real_dist = real_dist.reindex(
            combined_categories,
            fill_value=0
        )

        synthetic_dist = synthetic_dist.reindex(
            combined_categories,
            fill_value=0
        )

        # Total Variation Distance.
        tvd = 0.5 * np.abs(
            real_dist - synthetic_dist
        ).sum()

        results[col] = float(tvd)

    return results


def geographic_distribution_difference(
    reference_df,
    synthetic_df
):

    geo_columns = ['CITY', 'COUNTY']

    if not all(
        col in reference_df.columns
        and col in synthetic_df.columns
        for col in geo_columns
    ):
        return None

    reference_dist = reference_df[
        geo_columns
    ].value_counts(normalize=True)

    synthetic_dist = synthetic_df[
        geo_columns
    ].value_counts(normalize=True)

    combined_pairs = reference_dist.index.union(
        synthetic_dist.index
    )

    reference_dist = reference_dist.reindex(
        combined_pairs,
        fill_value=0
    )

    synthetic_dist = synthetic_dist.reindex(
        combined_pairs,
        fill_value=0
    )

    difference = 0.5 * np.abs(
        reference_dist - synthetic_dist
    ).sum()

    return float(difference)


def unseen_geographic_percentage(
    train_df,
    synthetic_df
):

    geo_columns = ['CITY', 'COUNTY']

    if not all(
        col in train_df.columns
        and col in synthetic_df.columns
        for col in geo_columns
    ):
        return None

    train_pairs = pd.MultiIndex.from_frame(
        train_df[geo_columns]
    )

    synthetic_pairs = pd.MultiIndex.from_frame(
        synthetic_df[geo_columns]
    )

    unseen = ~synthetic_pairs.isin(train_pairs)

    return float(unseen.mean() * 100)


def plot_distributions(
    reference_df,
    synthetic_df,
    model_name,
    numerical_columns
):

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    for col in numerical_columns:

        real_values = np.sort(
            reference_df[col].to_numpy(dtype=float)
        )

        synthetic_values = np.sort(
            synthetic_df[col].to_numpy(dtype=float)
        )

        real_cdf = np.arange(
            1,
            len(real_values) + 1
        ) / len(real_values)

        synthetic_cdf = np.arange(
            1,
            len(synthetic_values) + 1
        ) / len(synthetic_values)

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.step(
            real_values,
            real_cdf,
            where='post',
            label='Held-out Reference',
            color='steelblue'
        )

        ax.step(
            synthetic_values,
            synthetic_cdf,
            where='post',
            label='Synthetic',
            color='darkorange'
        )

        if col in [
            'HEALTHCARE_EXPENSES',
            'HEALTHCARE_COVERAGE'
        ]:
            ax.set_xscale('symlog', linthresh=1)

        ax.set_title(f'{model_name} - {col}')

        ax.set_xlabel(col)

        ax.set_ylabel('Cumulative Probability')

        ax.legend()

        ax.grid(alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            PLOT_DIR / f'{model_name}_{col}.png',
            dpi=150,
            bbox_inches='tight'
        )

        plt.close(fig)


def plot_categorical_differences(
    categorical_results,
    model_name
):

    if not categorical_results:
        return

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    columns = list(categorical_results.keys())

    values = list(categorical_results.values())

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        columns,
        values,
        color='steelblue'
    )

    ax.set_xlim(0, 1)

    ax.set_xlabel('Total Variation Distance')

    ax.set_title(
        f'{model_name} - Categorical Distribution Difference'
    )

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / f'{model_name}_categorical_difference.png',
        dpi=150,
        bbox_inches='tight'
    )

    plt.close(fig)


def evaluate_model(
    real_df,
    synthetic_df,
    numerical_columns,
    categorical_columns
):

    ks_results = perform_ks_test(
        real_df,
        synthetic_df,
        numerical_columns
    )

    jsd_results = calculate_jsd(
        real_df,
        synthetic_df,
        numerical_columns
    )

    correlation_results = correlation_difference(
        real_df,
        synthetic_df,
        numerical_columns
    )

    categorical_results = categorical_distribution_difference(
        real_df,
        synthetic_df,
        categorical_columns
    )

    geographic_difference = geographic_distribution_difference(
        real_df,
        synthetic_df
    )

    average_ks = mean_score([
        value['KS Statistic']
        for value in ks_results.values()
    ])

    average_jsd = mean_score(
        jsd_results.values()
    )

    average_categorical_difference = mean_score(
        categorical_results.values()
    )

    metrics = {
        'Reference Rows': int(len(real_df)),
        'Synthetic Rows': int(len(synthetic_df)),

        'Average KS Statistic': average_ks,

        'Average JSD': average_jsd,

        'Correlation Difference':
            correlation_results['Difference'],

        'Valid Correlation Pairs':
            correlation_results['Valid Pairs'],

        'Total Correlation Pairs':
            correlation_results['Total Pairs'],

        'Average Categorical Difference':
            average_categorical_difference,

        'Geographic Distribution Difference':
            geographic_difference,

        'KS Test Results': ks_results,

        'JSD Results': jsd_results,

        'Categorical Distribution Difference':
            categorical_results
    }

    return metrics


def save_results(results):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

    print(f'\nResults saved at: {RESULT_PATH}')


def log_metrics_to_mlflow(model_name, metrics):

    mlflow.set_experiment(
        'Synthetic_Data_Evaluation'
    )

    metric_names = {
        'Average KS Statistic': 'Average_KS',
        'Average JSD': 'Average_JSD',
        'Correlation Difference': 'Correlation_Difference',

        'Average Categorical Difference':
            'Average_Categorical_Difference',

        'Geographic Distribution Difference':
            'Geographic_Distribution_Difference'
    }

    with mlflow.start_run(
        run_name=f'{model_name}_Evaluation'
    ):

        mlflow.log_param('Model', model_name)

        mlflow.log_param(
            'Primary_Reference',
            'Held-out Test'
        )

        mlflow.log_param('JSD_Log_Base', 2)

        mlflow.log_param(
            'Test_Rows',
            metrics['Reference Rows']
        )

        mlflow.log_param(
            'Synthetic_Rows',
            metrics['Synthetic Rows']
        )

        # Log held-out evaluation metrics.
        for key, metric_name in metric_names.items():

            value = metrics.get(key)

            if value is not None:

                mlflow.log_metric(
                    f'Test_{metric_name}',
                    value
                )

        # Log training-reference comparison metrics.
        training_metrics = metrics[
            'Training Reference Metrics'
        ]

        for key, metric_name in metric_names.items():

            value = training_metrics.get(key)

            if value is not None:

                mlflow.log_metric(
                    f'Train_{metric_name}',
                    value
                )

        unseen_percentage = metrics.get(
            'Unseen City-County Percentage'
        )

        if unseen_percentage is not None:

            mlflow.log_metric(
                'Unseen_City_County_Percentage',
                unseen_percentage
            )

        mlflow.log_artifact(str(RESULT_PATH))

        for plot_path in sorted(
            PLOT_DIR.glob(f'{model_name}_*.png')
        ):

            mlflow.log_artifact(
                str(plot_path),
                artifact_path='plots'
            )


def compare_models(ctgan_metrics, tvae_metrics):

    print(f'\n{"=" * 60}')
    print('MODEL COMPARISON - HELD-OUT TEST DATA')
    print(f'{"=" * 60}\n')

    comparison_metrics = [
        'Average KS Statistic',
        'Average JSD',
        'Correlation Difference',
        'Average Categorical Difference',
        'Geographic Distribution Difference'
    ]

    for metric in comparison_metrics:

        ctgan_value = ctgan_metrics.get(metric)

        tvae_value = tvae_metrics.get(metric)

        if ctgan_value is None or tvae_value is None:

            print(f'{metric}: Comparison unavailable')

            continue

        print(f'\n{metric}')

        print(f'CTGAN: {ctgan_value:.6f}')

        print(f'TVAE: {tvae_value:.6f}')

        if np.isclose(ctgan_value, tvae_value):

            print('Result: Both models perform similarly')

        elif ctgan_value < tvae_value:

            print('Better Model: CTGAN')

        else:

            print('Better Model: TVAE')


def main():

    print('\nLoading fitted preprocessing state\n')

    state = load_preprocessing_state()

    print('\nLoading preprocessed training and test datasets\n')

    train_df = load_data(TRAIN_DATA_PATH, state)

    test_df = load_data(TEST_DATA_PATH, state)

    print('\nLoading generated synthetic datasets\n')

    ctgan_df = load_data(CTGAN_DATA_PATH, state)

    tvae_df = load_data(TVAE_DATA_PATH, state)

    categorical_columns = state['categorical_columns']

    numerical_columns = [
        col for col in state['columns']
        if col not in categorical_columns
    ]

    print(f'Training Dataset Shape: {train_df.shape}')

    print(f'Test Dataset Shape: {test_df.shape}')

    print(f'CTGAN Dataset Shape: {ctgan_df.shape}')

    print(f'TVAE Dataset Shape: {tvae_df.shape}')

    print(f'\nNumerical Columns: {numerical_columns}')

    print(f'Categorical Columns: {categorical_columns}')

    models = {
        'CTGAN': ctgan_df,
        'TVAE': tvae_df
    }

    final_results = {}

    for model_name, synthetic_df in models.items():

        print(f'\nEvaluating {model_name}\n')

        # Primary fidelity evaluation on unseen test data.
        test_metrics = evaluate_model(
            test_df,
            synthetic_df,
            numerical_columns,
            categorical_columns
        )

        # Secondary comparison against training data.
        train_metrics = evaluate_model(
            train_df,
            synthetic_df,
            numerical_columns,
            categorical_columns
        )

        test_metrics['Reference Split'] = 'Held-out Test'

        test_metrics['Training Reference Metrics'] = (
            train_metrics
        )

        test_metrics['Unseen City-County Percentage'] = (
            unseen_geographic_percentage(
                train_df,
                synthetic_df
            )
        )

        plot_distributions(
            test_df,
            synthetic_df,
            model_name,
            numerical_columns
        )

        plot_categorical_differences(
            test_metrics[
                'Categorical Distribution Difference'
            ],
            model_name
        )

        final_results[model_name] = test_metrics

    save_results(final_results)

    for model_name, metrics in final_results.items():

        log_metrics_to_mlflow(
            model_name,
            metrics
        )

    print('\nFINAL EVALUATION RESULTS\n')

    print(
        json.dumps(
            final_results,
            indent=4,
            allow_nan=False
        )
    )

    compare_models(
        final_results['CTGAN'],
        final_results['TVAE']
    )

    print('\nEvaluation completed successfully.')


if __name__ == '__main__':
    main()