import streamlit as st
import pandas as pd
import numpy as np
import kagglehub
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

st.set_page_config(
    page_title='Used Car Price Predictor',
    page_icon='🚗'
)

NUM = ['model_year', 'mileage_num']

CAT = [
    'brand', 'model', 'fuel_type', 'engine',
    'transmission', 'ext_col', 'int_col',
    'accident', 'clean_title'
]

LABELS = {
    3: [
        '$21,500 or less',
        'Above $21,500 through $42,598',
        'Above $42,598'
    ],
    10: [
        f'${i*10000:,} to under ${(i+1)*10000:,}'
        for i in range(9)
    ] + ['$90,000 or more']
}

EXOTIC_BRANDS = {
    'bugatti',
    'ferrari',
    'lamborghini',
    'mclaren',
    'rolls-royce',
    'rolls royce',
    'bentley',
    'aston martin',
    'koenigsegg',
    'pagani',
    'maybach',
    'maserati'
}


@st.cache_data
def load_data():

    path = Path(__file__).with_name('used_cars.csv')

    if not path.exists():
        path = Path(
            kagglehub.dataset_download(
                'taeefnajib/used-car-price-prediction-dataset'
            )
        ) / 'used_cars.csv'

    df = pd.read_csv(path).drop_duplicates().copy()

    for source, target in [
        ('price', 'price_num'),
        ('milage', 'mileage_num')
    ]:
        df[target] = pd.to_numeric(
            df[source].astype(str).str.replace(
                r'[^\d.]', '', regex=True
            ),
            errors='coerce'
        )

    df['model_year'] = pd.to_numeric(
        df['model_year'],
        errors='coerce'
    )

    df = df.replace(
        [np.inf, -np.inf], np.nan
    ).dropna(subset=['price_num'])

    return df[df.price_num > 0].copy()


@st.cache_resource
def train(df, n):

    pre = ColumnTransformer([
        (
            'numeric',
            Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]),
            NUM
        ),
        (
            'categorical',
            Pipeline([
                (
                    'imputer',
                    SimpleImputer(strategy='most_frequent')
                ),
                (
                    'encoder',
                    OneHotEncoder(handle_unknown='ignore')
                )
            ]),
            CAT
        )
    ])

    if n == 3:

        y = pd.cut(
            df.price_num,
            [0, 21500, 42598, np.inf],
            include_lowest=True
        ).cat.codes

        model = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation='relu',
            solver='adam',
            max_iter=300,
            early_stopping=True,
            random_state=42
        )

    else:

        y = pd.cut(
            df.price_num,
            list(range(0, 100000, 10000)) + [np.inf],
            right=False
        ).cat.codes

        model = SVC(
            kernel='rbf',
            C=10,
            gamma='scale',
            random_state=42
        )

    return Pipeline([
        ('preprocessor', pre),
        ('model', model)
    ]).fit(df[NUM + CAT], y)


def price_category(price, n):

    if n == 3:
        if price <= 21500:
            return 0
        elif price <= 42598:
            return 1
        return 2

    return min(9, int(price // 10000))


# Website header

st.title('🚗 Used Car Price Predictor')

st.caption(
    'Keegan Snyder | CS 480 | Keene State College | '
    'Academic Showcase 2026'
)

st.write(
    'Discover the estimated value of a used vehicle '
    'using machine learning and comparable vehicle data.'
)

try:
    df = load_data()

except Exception:
    st.error('Could not load the dataset.')
    st.stop()


# Research statistics

c1, c2, c3 = st.columns(3)

c1.metric('Dataset listings', f'{len(df):,}')
c2.metric('3 Categories', '81.55%')
c3.metric('10 Categories', '51.50%')

st.caption('Accuracy from the original research experiment.')

st.divider()


# Prediction settings

n = st.radio(
    'Prediction detail',
    [3, 10],
    format_func=lambda x: f'{x} price categories',
    horizontal=True
)

if n == 3:
    st.caption(
        'Neural Network | Broad price categories'
    )
else:
    st.caption(
        'Support Vector Machine | Detailed price categories'
    )


# Brand selection

brands = sorted(df.brand.dropna().unique())

default_brand = (
    brands.index('Toyota')
    if 'Toyota' in brands else 0
)

brand = st.selectbox(
    'Brand',
    brands,
    index=default_brand
)

is_exotic = brand.lower().strip() in EXOTIC_BRANDS


# Model selection

subset = df[df.brand == brand]

models = sorted(subset.model.dropna().unique())

model = st.selectbox(
    'Model',
    models,
    key=f'model_{brand}'
)

subset = subset[subset.model == model]


# Model year selection

years = sorted(
    subset.model_year.dropna().astype(int).unique(),
    reverse=True
)

if not years:
    st.info('No model years available.')
    st.stop()

a, b = st.columns(2)

year = a.selectbox(
    'Model year',
    years,
    key=f'year_{brand}_{model}'
)

year_subset = subset[subset.model_year == year]


# Mileage selection

median_mileage = year_subset.mileage_num.median()

if pd.isna(median_mileage):
    median_mileage = subset.mileage_num.median()

if pd.isna(median_mileage):
    median_mileage = 50000

mileage = b.number_input(
    'Mileage (miles)',
    min_value=0,
    max_value=1000000,
    value=int(np.clip(median_mileage, 0, 1000000)),
    step=1000,
    key=f'mileage_{brand}_{model}_{year}'
)


# Vehicle information

row = {
    'brand': brand,
    'model': model,
    'model_year': year,
    'mileage_num': mileage
}

with st.expander('Additional vehicle details (optional)'):

    for col in CAT[2:]:

        opts = sorted(
            year_subset[col].dropna().unique().tolist()
        )

        if not opts:
            opts = sorted(
                subset[col].dropna().unique().tolist()
            )

        if not opts:
            opts = sorted(
                df[col].dropna().unique().tolist()
            )

        choice = st.selectbox(
            col.replace('_', ' ').title(),
            ['Unknown / not specified'] + opts,
            key=f'{brand}_{model}_{year}_{col}'
        )

        row[col] = (
            np.nan
            if choice == 'Unknown / not specified'
            else choice
        )


# Prediction

if st.button(
    'Predict price range',
    type='primary',
    use_container_width=True
):

    with st.spinner('Calculating estimated value...'):

        pipe = train(df, n)

        result = int(
            pipe.predict(
                pd.DataFrame(
                    [row],
                    columns=NUM + CAT
                )
            )[0]
        )

    st.divider()

    st.subheader(f'{year} {brand} {model}')

    st.caption(f'{mileage:,} miles')


    # Find comparable vehicles

    comparable = subset.dropna(
        subset=[
            'model_year',
            'mileage_num',
            'price_num'
        ]
    ).copy()

    comparable = comparable[
        (comparable.model_year - year).abs() <= 2
    ]

    comparable = comparable[
        (comparable.mileage_num - mileage).abs()
        <= max(5000, mileage * 0.35)
    ]


    # Exotic and luxury vehicle estimates

    if is_exotic:

        reference_data = comparable

        if reference_data.empty:
            reference_data = year_subset

        if reference_data.empty:
            reference_data = subset

        median = float(reference_data.price_num.median())

        if pd.notna(median):

            st.metric(
                'Estimated vehicle value',
                f'${median:,.0f}'
            )

            reference = price_category(median, n)

            st.success(
                'Comparable price range: '
                + LABELS[n][reference]
            )

            st.caption(
                f'Comparable-based estimate using '
                f'{len(reference_data)} historical listing(s).'
            )

        else:

            st.info('No comparable pricing data available.')

        with st.expander('Machine learning result'):

            st.write(
                'Original ML prediction: '
                + LABELS[n][result]
            )


    # Standard vehicle predictions

    else:

        st.success(
            'Predicted price range: '
            + LABELS[n][result]
        )

        if not comparable.empty:

            median = float(comparable.price_num.median())

            st.metric(
                'Median comparable price',
                f'${median:,.0f}'
            )

            st.caption(
                f'Based on {len(comparable)} '
                'similar vehicle listings.'
            )


    # Comparable listings

    if not comparable.empty:

        with st.expander('View similar vehicles'):

            display = comparable[
                [
                    'brand',
                    'model',
                    'model_year',
                    'mileage_num',
                    'price_num'
                ]
            ].copy()

            display.columns = [
                'Brand',
                'Model',
                'Year',
                'Mileage',
                'Listed Price'
            ]

            display['Listed Price'] = display[
                'Listed Price'
            ].map(lambda x: f'${x:,.0f}')

            st.dataframe(
                display,
                use_container_width=True,
                hide_index=True
            )


st.divider()

st.caption(
    'Educational research tool. Estimates are based on '
    'historical vehicle data and may differ from current '
    'market values. Demo models are trained on all '
    'available data. Comparable-based estimates are '
    'separate from the original ML accuracy experiment.'
)

st.markdown(
    '[Dataset source](https://www.kaggle.com/datasets/'
    'taeefnajib/used-car-price-prediction-dataset)'
)
