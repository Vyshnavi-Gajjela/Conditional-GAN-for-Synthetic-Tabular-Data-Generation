import pandas as pd
import numpy as np


REFERENCE_DATE = pd.Timestamp('2024-01-01')

RARE_CATEGORY_THRESHOLD = 10

DROP_COLUMNS = [
    'Id', 'SSN', 'DRIVERS', 'PASSPORT',
    'FIRST', 'LAST', 'MAIDEN', 'PREFIX',
    'SUFFIX', 'ADDRESS', 'ZIP'
]

HIGH_CARDINALITY_COLUMNS = [
    'BIRTHPLACE',
    'CITY',
    'COUNTY'
]

NUMERICAL_COLUMNS = [
    'LAT',
    'LON',
    'HEALTHCARE_EXPENSES',
    'HEALTHCARE_COVERAGE',
    'AGE'
]

CATEGORICAL_COLUMNS = [
    'MARITAL',
    'RACE',
    'ETHNICITY',
    'GENDER',
    'BIRTHPLACE',
    'CITY',
    'STATE',
    'COUNTY',
    'IS_ALIVE'
]


def prepare_data(df):

    if df.empty:
        raise ValueError('The input dataset is empty.')

    df = df.copy()

    # Removes exact duplicate source records.
    df = df.drop_duplicates().reset_index(drop=True)

    required_columns = [
        'BIRTHDATE',
        'DEATHDATE'
    ] + [
        col for col in NUMERICAL_COLUMNS
        if col != 'AGE'
    ] + [
        col for col in CATEGORICAL_COLUMNS
        if col != 'IS_ALIVE'
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f'Missing required columns: {missing_columns}'
        )

    # Removing identifiers and unnecessary attributes.
    df = df.drop(columns=DROP_COLUMNS, errors='ignore')

    # Converts date columns.
    birth_dates = pd.to_datetime(
        df['BIRTHDATE'],
        errors='coerce'
    )

    death_dates = pd.to_datetime(
        df['DEATHDATE'],
        errors='coerce'
    )

    if birth_dates.isna().any():
        raise ValueError(
            'Invalid or missing birth dates detected.'
        )

    death_date_present = (
        df['DEATHDATE'].notna()
        & df['DEATHDATE'].astype(str).str.strip().ne('')
    )

    if (death_date_present & death_dates.isna()).any():
        raise ValueError('Invalid death dates detected.')

    if (birth_dates > REFERENCE_DATE).any():
        raise ValueError(
            'Birth dates after the reference date detected.'
        )

    if (death_dates < birth_dates).any():
        raise ValueError(
            'Death dates earlier than birth dates detected.'
        )

    # Determine survival status at the reference date.
    is_alive = (
        death_dates.isna()
        | (death_dates > REFERENCE_DATE)
    )

    # Living patients: age at reference date.
    # Deceased patients: age at death.
    end_dates = death_dates.where(
        ~is_alive,
        REFERENCE_DATE
    )

    # Calculate completed calendar years.
    age = end_dates.dt.year - birth_dates.dt.year

    birthday_not_reached = (
        (end_dates.dt.month < birth_dates.dt.month)
        |
        (
            (end_dates.dt.month == birth_dates.dt.month)
            & (end_dates.dt.day < birth_dates.dt.day)
        )
    )

    df['AGE'] = (
        age - birthday_not_reached.astype(int)
    ).astype(int)

    # Explicit string labels prevent Boolean conversion
    # when generated CSV files are loaded again.
    df['IS_ALIVE'] = np.where(
        is_alive,
        'Alive',
        'Deceased'
    )

    df = df.drop(
        columns=['BIRTHDATE', 'DEATHDATE'],
        errors='ignore'
    )

    df = df[
        CATEGORICAL_COLUMNS + NUMERICAL_COLUMNS
    ].copy()

    # Convert numerical features to numeric values.
    for col in NUMERICAL_COLUMNS:

        df[col] = pd.to_numeric(
            df[col],
            errors='coerce'
        )

        df[col] = df[col].replace(
            [np.inf, -np.inf],
            np.nan
        )

    # Mark invalid numerical values as missing.
    df.loc[df['AGE'] < 0, 'AGE'] = np.nan

    df.loc[
        df['HEALTHCARE_EXPENSES'] < 0,
        'HEALTHCARE_EXPENSES'
    ] = np.nan

    df.loc[
        df['HEALTHCARE_COVERAGE'] < 0,
        'HEALTHCARE_COVERAGE'
    ] = np.nan

    df.loc[
        ~df['LAT'].between(-90, 90),
        'LAT'
    ] = np.nan

    df.loc[
        ~df['LON'].between(-180, 180),
        'LON'
    ] = np.nan

    # Preserving missing categorical information.
    for col in CATEGORICAL_COLUMNS:

        df[col] = (
            df[col]
            .astype('string')
            .str.strip()
            .replace('', pd.NA)
            .fillna('UNKNOWN')
            .astype(str)
        )

    return df.reset_index(drop=True)


def preprocess_data(df, state=None, return_state=False):

    df = prepare_data(df)

    fitting = state is None

    # Learn preprocessing parameters only during fitting.
    if fitting:

        state = {
            'numerical_medians': {},
            'frequent_categories': {},
            'removed_constant_columns': [],
            'columns': [],
            'categorical_columns': []
        }

        # Learn numerical medians.
        for col in NUMERICAL_COLUMNS:

            median = df[col].median()

            if pd.isna(median):
                raise ValueError(
                    f'No valid numerical values found in {col}.'
                )

            state['numerical_medians'][col] = float(median)

        # Learn frequent categories from training data.
        for col in HIGH_CARDINALITY_COLUMNS:

            counts = df[col].value_counts()

            frequent = counts[
                counts >= RARE_CATEGORY_THRESHOLD
            ].index.tolist()

            state['frequent_categories'][col] = frequent

    for col in NUMERICAL_COLUMNS:

        df[col] = df[col].fillna(
            state['numerical_medians'][col]
        )

    # Grouping rare and unseen high-cardinality categories.
    for col in HIGH_CARDINALITY_COLUMNS:

        frequent = state['frequent_categories'][col]

        df[col] = df[col].where(
            df[col].isin(frequent)
            | df[col].eq('UNKNOWN'),
            'OTHER'
        )

    # Preserve valid age values.
    df['AGE'] = df['AGE'].round().astype(int)

    # Detect constant columns using training data only.
    if fitting:

        state['removed_constant_columns'] = [
            col for col in df.columns
            if df[col].nunique() <= 1
        ]

    df = df.drop(
        columns=state['removed_constant_columns'],
        errors='ignore'
    )

    # Store the training feature schema.
    if fitting:

        state['columns'] = df.columns.tolist()

        state['categorical_columns'] = [
            col for col in CATEGORICAL_COLUMNS
            if col in df.columns
        ]

    df = df[state['columns']].copy()

    cat_cols = state['categorical_columns'].copy()

    for col in cat_cols:
        df[col] = df[col].astype(str)

    df = df.reset_index(drop=True)

    # Final validation.
    if df.empty:
        raise ValueError(
            'No records remaining after preprocessing.'
        )

    if df.isna().any().any():
        raise ValueError(
            'Missing values remain after preprocessing.'
        )

    if return_state:
        return df, cat_cols, state

    return df, cat_cols