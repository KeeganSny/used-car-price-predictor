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
    'bugatti', 'ferrari', 'lamborghini',
    'mclaren', 'rolls-royce', 'rolls royce',
    'bentley', 'aston martin',
    'koenigsegg', 'pagani'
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
        df['model_year'], errors='coerce'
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


st.title('🚗 Used Car Price Predictor')

st.caption(
    'Keegan Snyder | CS 480 | Keene State College | '
    'Academic Showcase 2026'
)

st.write(
    'Enter vehicle information to predict a price '
    'range using machine learning.'
)

try:
    df = load_data()

except Exception:
    st.error(
        'Could not load the dataset. '
        'Please contact the app owner.'
    )
    st.stop()


# Research statistics

c1, c2, c3 = st.columns(3)

c1.metric('Dataset listings', f'{len(df):,}')
c2.metric('3 Categories', '81.55%')
c3.metric('10 Categories', '51.50%')

st.caption('Accuracy from the original research test.')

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
        'Neural Network — broader price ranges '
        'with higher research accuracy.'
    )
else:
    st.caption(
        'Support Vector Machine — more specific '
        'price ranges with lower research accuracy.'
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

if is_exotic:
    st.warning(
        'Rare luxury or exotic vehicle selected. '
        'The model may substantially underestimate '
        'the value of these vehicles.'
    )


# Model selection

subset = df[df.brand == brand]

models = sorted(subset.model.dropna().unique())

model = st.selectbox(
    'Model',
    models,
    key=f'model_{brand}'
)

subset = subset[subset.model == model]


# Restrict years to those present in the dataset

years = sorted(
    subset.model_year.dropna().astype(int).unique(),
    reverse=True
)

if not years:
    st.error('No valid model years available.')
    st.stop()

a, b = st.columns(2)

year = a.selectbox(
    'Model year',
    years,
    key=f'year_{brand}_{model}'
)

year_subset = subset[subset.model_year == year]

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

st.caption(
    f'{len(subset)} matching model listings in dataset. '
    f'{len(year_subset)} matching model-year listings.'
)

if len(subset) < 5:
    st.warning(
        'Very limited training examples for this vehicle. '
        'Predictions may be unreliable.'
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

    with st.spinner('Preparing model and predicting...'):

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

    st.subheader('Prediction results')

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

    unreliable = (
        is_exotic
        or len(subset) < 5
        or len(comparable) < 3
    )

    # Original machine learning result

    if unreliable:
        st.warning(
            'Low-confidence ML prediction: '
            + LABELS[n][result]
        )
    else:
        st.write(
            'Original ML prediction: '
            + LABELS[n][result]
        )

    # Comparable vehicle analysis

    if len(comparable):

        median = float(comparable.price_num.median())

        reference = price_category(median, n)

        categories = comparable.price_num.map(
            lambda price: price_category(price, n)
        )

        agreement = (categories == reference).mean()

        disagreement = abs(reference - result)

        if disagreement >= 2 and agreement >= 0.8:

            st.warning(
                'The machine learning prediction differs '
                'substantially from comparable listings.'
            )

            if len(comparable) >= 3:
                st.info(
                    'Comparable-based price range: '
                    + LABELS[n][reference]
                )
            else:
                st.warning(
                    'Comparable-based range: '
                    + LABELS[n][reference]
                    + ' (limited data)'
                )

        elif unreliable:

            st.warning(
                'Estimated price range: '
                + LABELS[n][result]
                + ' — use caution.'
            )

        else:

            st.success(
                'Predicted price range: '
                + LABELS[n][result]
            )

        st.metric(
            'Median comparable listing price',
            f'${median:,.0f}'
        )

        st.caption(
            f'{len(comparable)} nearby dataset listing(s). '
            'Historical asking prices, not current appraisals.'
        )

        if len(comparable) < 3:
            st.warning(
                'Very limited comparable data. '
                'This estimate may be inaccurate.'
            )

        with st.expander('View comparable vehicles'):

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

    else:

        st.warning(
            'No close same-model comparable vehicles '
            'were found. A reliable estimate cannot '
            'be established.'
        )

    if is_exotic:

        st.info(
            'Research limitation: rare and exotic cars '
            'may be underrepresented in the dataset. '
            'The highest detailed price category is '
            '$90,000+, so the model cannot distinguish '
            'between a $100,000 car and a $3 million car.'
        )


st.divider()

st.caption(
    'Educational estimate, not an appraisal. '
    'Unknown details are imputed. Demo models are '
    'retrained on all available data. Displayed test '
    'scores are from the original held-out research '
    'experiment. Comparable safeguards have not been '
    'evaluated by the original research accuracy tests. '
    'Market prices may differ.'
)

st.markdown(
    '[Dataset source](https://www.kaggle.com/datasets/'
    'taeefnajib/used-car-price-prediction-dataset)'
)
