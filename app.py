import os
import json
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocess import preprocess_data

st.set_page_config(
    page_title='Synthetic Healthcare Data Generator',
    layout='wide'
)

st.title('Synthetic Healthcare Data Generation using CTGAN and TVAE')

st.write('Generate realistic synthetic healthcare data and compare fidelity and privacy metrics.')

CTGAN_MODEL_PATH = 'outputs/ctgan_model.pkl'

TVAE_MODEL_PATH = 'outputs/tvae_model.pkl'

CTGAN_DATA_PATH = 'outputs/synthetic_ctgan.csv'

TVAE_DATA_PATH = 'outputs/synthetic_tvae.csv'

EVALUATION_PATH = 'outputs/evaluation_results.json'

PRIVACY_PATH = 'outputs/privacy_results.json'

@st.cache_resource
def load_model(model_path):

    if not os.path.exists(model_path):
        st.error(f'Model not found: {model_path}')
        st.stop()

    model = joblib.load(model_path)

    return model

@st.cache_data
def load_csv(path):

    if not os.path.exists(path):
        st.error(f'File not found: {path}')
        st.stop()

    df = pd.read_csv(path)

    return df

@st.cache_data
def load_json(path):

    if not os.path.exists(path):
        st.error(f'File not found: {path}')
        st.stop()

    with open(path,'r') as file:
        data = json.load(file)

    return data

model_option = st.sidebar.selectbox(
    'Select Model',
    ['CTGAN','TVAE']
)

num_samples = st.sidebar.slider(
    'Number of Samples',
    min_value=10,
    max_value=1000,
    value=100,
    step=10
)

if model_option == 'CTGAN':

    model = load_model(CTGAN_MODEL_PATH)

    synthetic_data = load_csv(CTGAN_DATA_PATH)

else:

    model = load_model(TVAE_MODEL_PATH)

    synthetic_data = load_csv(TVAE_DATA_PATH)

evaluation_results = load_json(EVALUATION_PATH)

privacy_results = load_json(PRIVACY_PATH)

st.sidebar.success(f'{model_option} model loaded successfully')

if st.sidebar.button('Generate Synthetic Data'):

    generated_data = model.sample(num_samples)

    generated_data = generated_data.drop_duplicates()

    generated_data = generated_data.dropna()

    if 'AGE' in generated_data.columns:
        generated_data['AGE'] = generated_data['AGE'].round().astype(int)

    generated_data = generated_data.reset_index(drop=True)

    st.subheader('Generated Synthetic Data')

    st.dataframe(generated_data.head(20))

    csv = generated_data.to_csv(index=False).encode('utf-8')

    st.download_button(
        label='Download Synthetic CSV',
        data=csv,
        file_name=f'synthetic_{model_option.lower()}.csv',
        mime='text/csv'
    )

st.subheader('Synthetic Dataset Preview')

st.dataframe(synthetic_data.head(20))

st.subheader('Evaluation Metrics')

evaluation_metrics = evaluation_results[model_option]

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

metric_col1.metric(
    'Average KS',
    round(evaluation_metrics['Average KS Statistic'],4)
)

metric_col2.metric(
    'Average JSD',
    round(evaluation_metrics['Average JSD'],4)
)

metric_col3.metric(
    'Correlation Difference',
    round(evaluation_metrics['Correlation Difference'],4)
)

metric_col4.metric(
    'Categorical Difference',
    round(evaluation_metrics['Average Categorical Difference'],4)
)

st.subheader('Privacy Metrics')

privacy_metrics = privacy_results[model_option]['Privacy Metrics']

privacy_col1, privacy_col2, privacy_col3, privacy_col4 = st.columns(4)

privacy_col1.metric(
    'Average Distance',
    round(privacy_metrics['Average Distance'],4)
)

privacy_col2.metric(
    'Minimum Distance',
    round(privacy_metrics['Minimum Distance'],4)
)

privacy_col3.metric(
    'Median Distance',
    round(privacy_metrics['Median Distance'],4)
)

privacy_col4.metric(
    'Duplicate Percentage',
    round(privacy_metrics['Exact Duplicate Percentage'],4)
)

st.write(
    f"Privacy Interpretation: {privacy_results[model_option]['Interpretation']}"
)

st.subheader('Distribution Comparison')

selected_columns = [
    'AGE',
    'LAT',
    'LON',
    'HEALTHCARE_EXPENSES',
    'HEALTHCARE_COVERAGE'
]

real_raw = pd.read_csv('data/patients.csv')

real_data, _ = preprocess_data(real_raw)

for col in selected_columns:

    if col not in synthetic_data.columns or col not in real_data.columns:
        continue

    fig, ax = plt.subplots(figsize=(8,5))

    sns.kdeplot(
        real_data[col],
        label='Real',
        fill=True,
        ax=ax
    )

    sns.kdeplot(
        synthetic_data[col],
        label='Synthetic',
        fill=True,
        ax=ax
    )

    ax.set_title(f'{model_option} - {col}')

    ax.legend()

    st.pyplot(fig)

st.subheader('Model Comparison')

comparison_df = pd.DataFrame({
    'Metric': [
        'Average KS',
        'Average JSD',
        'Correlation Difference',
        'Categorical Difference'
    ],
    'CTGAN': [
        evaluation_results['CTGAN']['Average KS Statistic'],
        evaluation_results['CTGAN']['Average JSD'],
        evaluation_results['CTGAN']['Correlation Difference'],
        evaluation_results['CTGAN']['Average Categorical Difference']
    ],
    'TVAE': [
        evaluation_results['TVAE']['Average KS Statistic'],
        evaluation_results['TVAE']['Average JSD'],
        evaluation_results['TVAE']['Correlation Difference'],
        evaluation_results['TVAE']['Average Categorical Difference']
    ]
})

st.dataframe(comparison_df)

st.success('Synthetic Healthcare Data Pipeline Loaded Successfully')