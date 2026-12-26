import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.generator import load_generation_context, load_model, generate_synthetic_data
from src.evaluation import load_data

st.set_page_config(page_title='Synthetic Healthcare Data Generator', page_icon='🧬', layout='wide')

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / 'outputs'
PLOT_DIR = OUTPUT_DIR / 'plots'

STATE_PATH = OUTPUT_DIR / 'preprocessing_state.json'
TRAIN_DATA_PATH = OUTPUT_DIR / 'train_processed.csv'
TEST_DATA_PATH = OUTPUT_DIR / 'test_processed.csv'
EVALUATION_PATH = OUTPUT_DIR / 'evaluation_results.json'
PRIVACY_PATH = OUTPUT_DIR / 'privacy_results.json'
TRAINING_SUMMARY_PATH = OUTPUT_DIR / 'training_summary.json'

MODEL_PATHS = {'CTGAN': OUTPUT_DIR / 'ctgan_model.pkl', 'TVAE': OUTPUT_DIR / 'tvae_model.pkl'}

SYNTHETIC_DATA_PATHS = {'CTGAN': OUTPUT_DIR / 'synthetic_ctgan.csv', 'TVAE': OUTPUT_DIR / 'synthetic_tvae.csv'}


def file_version(path):
    return path.stat().st_mtime_ns


@st.cache_resource(show_spinner=False, max_entries=2)
def load_cached_model(model_path, artifact_version):
    model = load_model(Path(model_path))
    model_lock = threading.Lock()
    return model, model_lock


@st.cache_data(show_spinner=False)
def load_cached_context(state_version, train_version):
    return load_generation_context()


@st.cache_data(show_spinner=False)
def load_cached_csv(path, state, artifact_version):
    return load_data(Path(path), state)


@st.cache_data(show_spinner=False)
def load_cached_json(path, artifact_version):
    with open(path, 'r', encoding='utf-8') as file:
        return json.load(file)


def validate_artifacts():
    required_files = [STATE_PATH, TRAIN_DATA_PATH, TEST_DATA_PATH, EVALUATION_PATH, PRIVACY_PATH, TRAINING_SUMMARY_PATH, *MODEL_PATHS.values(), *SYNTHETIC_DATA_PATHS.values()]

    missing_files = [path.name for path in required_files if not path.is_file()]

    if missing_files:
        st.error('Required pipeline artifacts are missing.')

        for name in missing_files:
            st.write(f'- {name}')

        st.info('Run python main.py to train the models and generate all required outputs.')
        st.stop()


def format_metric(value, percentage=False):
    if value is None:
        return 'N/A'

    try:
        value = float(value)

        if not np.isfinite(value):
            return 'N/A'

        if percentage:
            return f'{value:.2f}%'

        return f'{value:.4f}'

    except (ValueError, TypeError):
        return 'N/A'


def better_model(ctgan_value, tvae_value):
    if ctgan_value is None or tvae_value is None:
        return 'Unavailable'

    if np.isclose(ctgan_value, tvae_value):
        return 'Similar'

    if ctgan_value < tvae_value:
        return 'CTGAN'

    return 'TVAE'


st.title('🧬 Synthetic Healthcare Data Generator')

st.markdown('Generate and evaluate synthetic healthcare records using **CTGAN** and **TVAE**, trained on the Synthea synthetic patient dataset.')

validate_artifacts()

try:
    state_version = file_version(STATE_PATH)

    state, train_df = load_cached_context(state_version, file_version(TRAIN_DATA_PATH))

    test_df = load_cached_csv(str(TEST_DATA_PATH), state, file_version(TEST_DATA_PATH))

    evaluation_results = load_cached_json(str(EVALUATION_PATH), file_version(EVALUATION_PATH))

    privacy_results = load_cached_json(str(PRIVACY_PATH), file_version(PRIVACY_PATH))

    training_summary = load_cached_json(str(TRAINING_SUMMARY_PATH), file_version(TRAINING_SUMMARY_PATH))

    synthetic_datasets = {}

    for model_name, path in SYNTHETIC_DATA_PATHS.items():
        synthetic_datasets[model_name] = load_cached_csv(str(path), state, file_version(path))

    for model_name in MODEL_PATHS:
        evaluation = evaluation_results[model_name]
        privacy = privacy_results[model_name]

        if evaluation.get('Reference Split') != 'Held-out Test':
            raise ValueError(f'Outdated evaluation report for {model_name}.')

        if evaluation.get('Reference Rows') != len(test_df):
            raise ValueError(f'Test dataset mismatch for {model_name}.')

        if evaluation.get('Synthetic Rows') != len(synthetic_datasets[model_name]):
            raise ValueError(f'Synthetic dataset mismatch for {model_name}.')

        if 'Baseline Metrics' not in privacy:
            raise ValueError(f'Outdated privacy report for {model_name}.')

        if privacy['Privacy Metrics']['Reference Rows'] != len(train_df):
            raise ValueError(f'Privacy reference mismatch for {model_name}.')

        if privacy['Privacy Metrics']['Evaluated Rows'] != len(synthetic_datasets[model_name]):
            raise ValueError(f'Privacy evaluation mismatch for {model_name}.')

        if privacy['Baseline Metrics']['Evaluated Rows'] != len(test_df):
            raise ValueError(f'Privacy baseline mismatch for {model_name}.')

except Exception as error:
    st.error(f'Unable to load pipeline artifacts: {error}')
    st.info('Run the updated training, generation, evaluation and privacy pipeline using python main.py.')
    st.stop()


overview_col1, overview_col2, overview_col3, overview_col4 = st.columns(4)

overview_col1.metric('Training Records', f'{len(train_df):,}')
overview_col2.metric('Held-out Test Records', f'{len(test_df):,}')
overview_col3.metric('Model Features', len(state['columns']))
overview_col4.metric('Generative Models', len(MODEL_PATHS))

st.divider()

st.sidebar.header('Generation Settings')

model_option = st.sidebar.selectbox('Select Model', options=['CTGAN', 'TVAE'])

num_samples = st.sidebar.slider('Number of Samples', min_value=10, max_value=1000, value=100, step=10)

generation_mode = st.sidebar.radio('Generation Mode', options=['Unconditional', 'Conditional'])

conditions = {}
selected_conditions = []

if generation_mode == 'Conditional':
    st.sidebar.markdown('### Select Conditions')

    selected_conditions = st.sidebar.multiselect('Conditional Features', options=state['categorical_columns'], max_selections=2)

    matching_reference = train_df.copy()

    for col in selected_conditions:
        allowed_values = sorted(matching_reference[col].astype(str).unique().tolist())

        if not allowed_values:
            st.sidebar.warning('No observed values for this combination.')
            break

        selected_value = st.sidebar.selectbox(f'Select {col}', options=allowed_values, key=f'condition_{col}')

        conditions[col] = selected_value

        matching_reference = matching_reference[matching_reference[col].astype(str) == selected_value]

    if not selected_conditions:
        st.sidebar.info('Select at least one conditional feature.')

    st.sidebar.caption('Generated records must satisfy the selected conditions.')


generate_disabled = generation_mode == 'Conditional' and (not conditions or len(conditions) != len(selected_conditions))

generate_clicked = st.sidebar.button('Generate Synthetic Data', type='primary', disabled=generate_disabled)

st.sidebar.divider()
st.sidebar.subheader('Model Configuration')

st.sidebar.write(f"**Epochs:** {training_summary[model_option]['Epochs']}")
st.sidebar.write(f"**Batch Size:** {training_summary[model_option]['Batch Size']}")
st.sidebar.write(f"**Training Time:** {training_summary[model_option]['Training Time Seconds']:.2f} seconds")

st.sidebar.caption('Models are loaded on demand to reduce initial startup time.')


if generate_clicked:
    try:
        model_path = MODEL_PATHS[model_option]
        model_version = file_version(model_path)

        with st.spinner(f'Generating {num_samples} records using {model_option}...'):
            model, model_lock = load_cached_model(str(model_path), model_version)

            with model_lock:
                generated_data = generate_synthetic_data(model=model, num_samples=num_samples, state=state, train_df=train_df, conditions=conditions, max_attempts=30)

        st.session_state['generated_result'] = {'data': generated_data, 'model': model_option, 'mode': generation_mode, 'conditions': conditions.copy(), 'requested_rows': num_samples, 'model_version': model_version, 'state_version': state_version}

        st.success(f'Successfully generated {len(generated_data):,} synthetic records using {model_option}.')

    except Exception as error:
        st.error(f'Synthetic data generation failed: {error}')
        st.info('Try fewer samples or less restrictive conditions.')


generation_tab, evaluation_tab, privacy_tab, distribution_tab, comparison_tab = st.tabs(['Synthetic Generation', 'Fidelity Evaluation', 'Privacy Analysis', 'Distributions', 'Model Comparison'])


with generation_tab:
    st.header('Synthetic Data Generation')

    result = st.session_state.get('generated_result')

    if result is not None:
        current_model_version = file_version(MODEL_PATHS[result['model']])

        if result['state_version'] != state_version or result['model_version'] != current_model_version:
            st.session_state.pop('generated_result', None)
            result = None

    if result is not None:
        generated_data = result['data']

        st.subheader('Latest Generated Dataset')

        generated_col1, generated_col2, generated_col3 = st.columns(3)

        generated_col1.metric('Generated Records', len(generated_data))
        generated_col2.metric('Features', generated_data.shape[1])
        generated_col3.metric('Model Used', result['model'])

        st.write(f"**Generation Mode:** {result['mode']}")

        if result['conditions']:
            st.write('**Applied Conditions:**')
            st.json(result['conditions'])

        st.caption('The displayed data belongs to the last successful generation. Sidebar changes apply to the next request.')

        st.dataframe(generated_data.head(100), hide_index=True)

        csv_data = generated_data.to_csv(index=False).encode('utf-8')

        st.download_button(label='Download Generated CSV', data=csv_data, file_name=f"synthetic_{result['model'].lower()}.csv", mime='text/csv')

    else:
        st.info('Choose a model and generation settings from the sidebar, then click Generate Synthetic Data.')

    st.divider()

    st.subheader(f'{model_option} Saved Benchmark Dataset')

    synthetic_data = synthetic_datasets[model_option]

    st.caption('This dataset was produced during the evaluation pipeline. It is separate from newly generated records.')

    st.write(f'**Records:** {len(synthetic_data):,}')

    st.dataframe(synthetic_data.head(20), hide_index=True)

    st.download_button(label='Download Benchmark Dataset', data=synthetic_data.to_csv(index=False).encode('utf-8'), file_name=f'{model_option.lower()}_benchmark.csv', mime='text/csv', key='benchmark_download')


with evaluation_tab:
    st.header(f'{model_option} Fidelity Evaluation')

    st.caption('Metrics are calculated from the saved benchmark dataset against held-out Synthea test records.')

    evaluation_metrics = evaluation_results[model_option]

    metric_definitions = [('Average KS Statistic', 'Average KS'), ('Average JSD', 'JS Divergence'), ('Correlation Difference', 'Correlation Difference'), ('Average Categorical Difference', 'Categorical Difference')]

    metric_columns = st.columns(4)

    for column, (key, label) in zip(metric_columns, metric_definitions):
        column.metric(label, format_metric(evaluation_metrics.get(key)))

    st.info('Lower values indicate closer agreement with the reference dataset for these fidelity metrics.')

    st.caption('Jensen-Shannon divergence uses logarithm base 2.')

    valid_pairs = evaluation_metrics.get('Valid Correlation Pairs', 0)
    total_pairs = evaluation_metrics.get('Total Correlation Pairs', 0)

    st.write(f'**Valid Correlation Pairs:** {valid_pairs}/{total_pairs}')

    if valid_pairs < total_pairs:
        st.warning('Some correlations were undefined, often because one or more generated features were constant.')

    st.subheader('Geographic Fidelity')

    geo_col1, geo_col2 = st.columns(2)

    geo_col1.metric('City-County Distribution Difference', format_metric(evaluation_metrics.get('Geographic Distribution Difference')))

    geo_col2.metric('Unseen City-County Combinations', format_metric(evaluation_metrics.get('Unseen City-County Percentage'), percentage=True))

    st.caption('Observed city-county combinations do not establish the accuracy of associated geographic coordinates.')

    st.subheader('Training vs Held-out Fidelity')

    training_metrics = evaluation_metrics['Training Reference Metrics']

    split_comparison = []

    for key, label in metric_definitions:
        split_comparison.append({'Metric': label, 'Training Reference': format_metric(training_metrics.get(key)), 'Held-out Reference': format_metric(evaluation_metrics.get(key))})

    st.dataframe(pd.DataFrame(split_comparison), hide_index=True)

    st.subheader('Per-feature Numerical Evaluation')

    numerical_results = []

    for col, result in evaluation_metrics['KS Test Results'].items():
        numerical_results.append({'Feature': col, 'KS Statistic': result['KS Statistic'], 'P Value': result['P Value'], 'JS Divergence': evaluation_metrics['JSD Results'].get(col)})

    st.dataframe(pd.DataFrame(numerical_results), hide_index=True)

    st.caption('KS p-values are supplementary statistical diagnostics, not model accuracy scores.')

    st.subheader('Per-feature Categorical Evaluation')

    categorical_results = evaluation_metrics['Categorical Distribution Difference']

    categorical_df = pd.DataFrame({'Feature': list(categorical_results.keys()), 'Total Variation Distance': list(categorical_results.values())})

    st.dataframe(categorical_df, hide_index=True)

    if not categorical_df.empty:
        st.bar_chart(categorical_df.set_index('Feature'))


with privacy_tab:
    st.header(f'{model_option} Privacy Analysis')

    privacy_report = privacy_results[model_option]

    privacy_metrics = privacy_report['Privacy Metrics']
    baseline_metrics = privacy_report['Baseline Metrics']

    privacy_col1, privacy_col2, privacy_col3, privacy_col4 = st.columns(4)

    privacy_col1.metric('Average NN Distance', format_metric(privacy_metrics['Average Distance']))

    privacy_col2.metric('Minimum NN Distance', format_metric(privacy_metrics['Minimum Distance']))

    privacy_col3.metric('Median NN Distance', format_metric(privacy_metrics['Median Distance']))

    privacy_col4.metric('Exact Training Matches', format_metric(privacy_metrics['Exact Duplicate Percentage'], percentage=True))

    st.subheader('Comparison with Held-out Baseline')

    privacy_metric_names = ['Average Distance', 'Minimum Distance', 'Median Distance', 'Maximum Distance', '5th Percentile Distance', '95th Percentile Distance', 'Exact Duplicate Percentage']

    privacy_comparison = []

    for metric in privacy_metric_names:
        is_percentage = metric == 'Exact Duplicate Percentage'

        privacy_comparison.append({'Metric': metric, 'Synthetic to Training': format_metric(privacy_metrics.get(metric), percentage=is_percentage), 'Held-out to Training': format_metric(baseline_metrics.get(metric), percentage=is_percentage)})

    st.dataframe(pd.DataFrame(privacy_comparison), hide_index=True)

    st.metric('Generated Records Below Baseline 5th Percentile', format_metric(privacy_metrics.get('Percentage Below Baseline 5th Percentile'), percentage=True))

    st.subheader('Interpretation')

    st.write(privacy_report['Interpretation'])

    st.warning('These metrics measure similarity to training records. They do not provide a formal anonymity guarantee, differential privacy guarantee or certification of safety for real patient data.')

    st.caption('A larger distance does not automatically imply better privacy. It may indicate reduced data fidelity.')


with distribution_tab:
    st.header('Distribution Comparison')

    st.caption('Precomputed empirical cumulative distribution plots compare the saved synthetic dataset with held-out reference records.')

    numerical_columns = [col for col in state['columns'] if col not in state['categorical_columns']]

    plot_options = numerical_columns + ['Categorical Distribution Difference']

    selected_feature = st.selectbox('Select Feature', options=plot_options)

    if selected_feature == 'Categorical Distribution Difference':
        plot_path = PLOT_DIR / f'{model_option}_categorical_difference.png'

    else:
        plot_path = PLOT_DIR / f'{model_option}_{selected_feature}.png'

    if plot_path.is_file():
        st.image(str(plot_path), caption=f'{model_option} - {selected_feature}')

    else:
        st.warning('The selected plot is missing. Run src/evaluation.py to regenerate it.')

    st.divider()

    st.subheader('Compare Models for Selected Feature')

    comparison_plot_cols = st.columns(2)

    for column, model_name in zip(comparison_plot_cols, ['CTGAN', 'TVAE']):

        if selected_feature == 'Categorical Distribution Difference':
            path = PLOT_DIR / f'{model_name}_categorical_difference.png'

        else:
            path = PLOT_DIR / f'{model_name}_{selected_feature}.png'

        with column:
            st.subheader(model_name)

            if path.is_file():
                st.image(str(path))

            else:
                st.warning('Plot unavailable.')


with comparison_tab:
    st.header('CTGAN vs TVAE')

    st.write('The following comparison uses the same held-out reference dataset and evaluation methodology for both models.')

    comparison_metrics = ['Average KS Statistic', 'Average JSD', 'Correlation Difference', 'Average Categorical Difference', 'Geographic Distribution Difference']

    comparison_results = []

    for metric in comparison_metrics:
        ctgan_value = evaluation_results['CTGAN'].get(metric)
        tvae_value = evaluation_results['TVAE'].get(metric)

        winner = better_model(ctgan_value, tvae_value)

        if metric == 'Correlation Difference':
            incomplete_correlations = any(evaluation_results[name].get('Valid Correlation Pairs') != evaluation_results[name].get('Total Correlation Pairs') for name in ['CTGAN', 'TVAE'])

            if incomplete_correlations:
                winner = 'Incomplete correlation pairs'

        comparison_results.append({'Metric': metric, 'CTGAN': format_metric(ctgan_value), 'TVAE': format_metric(tvae_value), 'Better Model': winner})

    st.dataframe(pd.DataFrame(comparison_results), hide_index=True)

    st.subheader('Visual Metric Comparison')

    selected_metric = st.selectbox('Select Evaluation Metric', options=comparison_metrics)

    chart_data = pd.DataFrame({'Model': ['CTGAN', 'TVAE'], 'Metric Value': [evaluation_results['CTGAN'].get(selected_metric), evaluation_results['TVAE'].get(selected_metric)]}).dropna()

    if not chart_data.empty:
        st.bar_chart(chart_data.set_index('Model'))

    else:
        st.info('The selected metric is unavailable.')

    st.subheader('Training Performance')

    training_comparison = pd.DataFrame([{'Model': model_name, 'Epochs': training_summary[model_name]['Epochs'], 'Batch Size': training_summary[model_name]['Batch Size'], 'Training Time (Seconds)': round(training_summary[model_name]['Training Time Seconds'], 2), 'Sampling Validation': 'Passed' if training_summary[model_name]['Validation Passed'] else 'Failed'} for model_name in ['CTGAN', 'TVAE']])

    st.dataframe(training_comparison, hide_index=True)

    st.info('Neither model is automatically the overall winner. Model selection depends on numerical fidelity, categorical fidelity, correlations, utility and privacy requirements.')


st.divider()

st.caption('Research and demonstration project using Synthea reference data. Generated records are not intended for clinical decision-making.')