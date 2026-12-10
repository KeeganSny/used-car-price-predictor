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

st.set_page_config(page_title='Used Car Price Predictor', page_icon='🚗')
NUM = ['model_year','mileage_num']
CAT = ['brand','model','fuel_type','engine','transmission','ext_col','int_col','accident','clean_title']
LABELS = {3:['$21,500 or less','Above $21,500 through $42,598','Above $42,598'],10:[f'${i*10000:,} to under ${(i+1)*10000:,}' for i in range(9)]+['$90,000 or more']}

@st.cache_data
def load_data():
    path = Path(__file__).with_name('used_cars.csv')
    if not path.exists():
        path = Path(kagglehub.dataset_download('taeefnajib/used-car-price-prediction-dataset')) / 'used_cars.csv'
    df = pd.read_csv(path).drop_duplicates().copy()
    for source, target in [('price','price_num'),('milage','mileage_num')]:
        df[target] = pd.to_numeric(df[source].astype(str).str.replace(r'[^\d.]','',regex=True),errors='coerce')
    df['model_year'] = pd.to_numeric(df['model_year'],errors='coerce')
    df = df.replace([np.inf,-np.inf],np.nan).dropna(subset=['price_num'])
    return df[df.price_num > 0].copy()

@st.cache_resource
def train(df, n):
    pre = ColumnTransformer([('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),NUM),('categorical',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',OneHotEncoder(handle_unknown='ignore'))]),CAT)])
    if n == 3:
        y = pd.cut(df.price_num,[0,21500,42598,np.inf],include_lowest=True).cat.codes
        model = MLPClassifier(hidden_layer_sizes=(128,64),activation='relu',solver='adam',max_iter=300,early_stopping=True,random_state=42)
    else:
        y = pd.cut(df.price_num,list(range(0,100000,10000))+[np.inf],right=False).cat.codes
        model = SVC(kernel='rbf',C=10,gamma='scale',random_state=42)
    return Pipeline([('preprocessor',pre),('model',model)]).fit(df[NUM+CAT],y)

st.title('🚗 Used Car Price Predictor')
st.caption('CS 480 | Keene State College | Research showcase')
st.write('Enter vehicle information to predict a price range using machine learning.')
try:
    df = load_data()
except Exception as e:
    st.error('Could not load the dataset. Please contact the app owner.')
    st.stop()
n = st.radio('Prediction detail',[3,10],format_func=lambda x: f'{x} price categories',horizontal=True)
st.caption('Research test accuracy: 81.55% (Neural Network, 3 categories) or 51.50% (SVM, 10 categories).')
brand = st.selectbox('Brand',sorted(df.brand.dropna().unique()))
subset = df[df.brand == brand]
model = st.selectbox('Model',sorted(subset.model.dropna().unique()))
subset = subset[subset.model == model]
a,b = st.columns(2)
year = a.number_input('Model year',min_value=int(df.model_year.min()),max_value=int(df.model_year.max()),value=int(subset.model_year.median()),step=1)
mileage = b.number_input('Mileage (miles)',min_value=0,max_value=1000000,value=int(subset.mileage_num.median()),step=1000)
row = {'brand':brand,'model':model,'model_year':year,'mileage_num':mileage}
with st.expander('Additional vehicle details (optional)'):
    for col in CAT[2:]:
        opts = sorted(subset[col].dropna().unique().tolist())
        if not opts: opts = sorted(df[col].dropna().unique().tolist())
        choice = st.selectbox(col.replace('_',' ').title(),['Unknown / not specified']+opts)
        row[col] = np.nan if choice == 'Unknown / not specified' else choice
if st.button('Predict price range',type='primary'):
    with st.spinner('Preparing model and predicting...'):
        pipe = train(df,n)
        result = int(pipe.predict(pd.DataFrame([row],columns=NUM+CAT))[0])
    # Compare with nearby examples of the same make and model.
    comparable = subset.dropna(subset=['model_year','mileage_num','price_num']).copy()
    comparable = comparable[(comparable.model_year-year).abs() <= 2]
    comparable = comparable[(comparable.mileage_num-mileage).abs() <= max(5000, mileage*0.35)]
    def price_category(price):
        if n == 3:
            return 0 if price <= 21500 else (1 if price <= 42598 else 2)
        return min(9, int(price // 10000))
    st.write('Original ML prediction: '+LABELS[n][result])
    if len(comparable):
        median = float(comparable.price_num.median())
        reference = price_category(median)
        # Require a large category disagreement and a consistent comparable range.
        categories = comparable.price_num.map(price_category)
        if abs(reference-result) >= 2 and (categories == reference).mean() >= 0.8:
            if len(comparable) >= 3:
                st.success('Comparable-adjusted price range: '+LABELS[n][reference])
            else:
                st.warning('ML estimate is unreliable. Comparable-based range: '+LABELS[n][reference]+' (low confidence)')
        else:
            st.success('Predicted price range: '+LABELS[n][result])
        st.caption(f'{len(comparable)} nearby dataset listing(s); median listed price: ${median:,.0f}. Historical asking prices, not current appraisals.')
        if len(comparable) < 3:
            st.warning('Very limited comparable data. Treat this estimate cautiously.')
    else:
        st.success('Predicted price range: '+LABELS[n][result])
        st.warning('No close same-model comparables found. This estimate may be unreliable.')
st.caption('Educational estimate, not an appraisal. Unknown details are imputed. Demo models are retrained on all available data; displayed test scores are from the original held-out research experiment. Comparable safeguards are a new demo feature and have not been evaluated by the original research accuracy tests. Market prices may differ.')
st.markdown('[Dataset source](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset)')
