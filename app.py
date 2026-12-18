# Beijing Air Quality Dashboard (grid layout)
import streamlit as st
import pandas as pd
import joblib

# wide = use the full width of the screen
st.set_page_config(page_title='Beijing Air Quality', layout='wide')
st.title('Beijing Air Quality - Monitoring & Prediction')
st.caption('Data: Beijing Multi-Site Air Quality (UCI, Chen 2017) - 12 stations, hourly readings, 2013-2017')


# Load the files saved from the notebook (cache = load them once, not on every click)
@st.cache_resource
def load_files():
    data = pd.read_parquet('dashboard_data.parquet')
    model = joblib.load('pm25_model.joblib')
    features = joblib.load('features.joblib')
    scores = pd.read_csv('scores.csv')
    return data, model, features, scores


data, model, features, scores = load_files()

pollutants = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']
weather = ['TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']

# ---------- Sidebar: filters ----------
st.sidebar.header('Filters')
station = st.sidebar.selectbox('Station', sorted(data['Station'].unique()))
start = st.sidebar.date_input('Start date', pd.Timestamp('2016-12-01'))
end = st.sidebar.date_input('End date', pd.Timestamp('2016-12-31'))

st.sidebar.header('Next-hour prediction')
day = st.sidebar.date_input('Day', pd.Timestamp('2016-12-10'))
hour = st.sidebar.slider('Hour', 0, 23, 12)

# Keep only this station and this period (+1 day so the end day is included)
station_data = data[data['Station'] == station]
selected = station_data[(station_data['Date'] >= pd.Timestamp(start)) &
                        (station_data['Date'] < pd.Timestamp(end) + pd.Timedelta(days=1))]

if selected.empty:
    st.warning('No data for this period')
    st.stop()

# ---------- Prediction for the chosen hour ----------
time = pd.Timestamp(day) + pd.Timedelta(hours=hour)
row = station_data[station_data['Date'] == time]
prediction = None
if not row.empty and not row[features].isna().any().any():
    prediction = max(model.predict(row[features])[0], 0)

# ---------- Row 1: number cards ----------
card1, card2, card3, card4, card5 = st.columns(5)
card1.metric('Average PM2.5 (µg/m³)', round(selected['PM2.5'].mean(), 1), border=True)
card2.metric('Average PM10 (µg/m³)', round(selected['PM10'].mean(), 1), border=True)
card3.metric('Average temperature (°C)', round(selected['TEMP'].mean(), 1), border=True)
card4.metric('Average wind speed (m/s)', round(selected['WSPM'].mean(), 1), border=True)

if prediction is None:
    card5.metric('Predicted PM2.5, next hour', 'N/A', border=True)
    st.sidebar.warning('No complete data at this hour. Try another hour.')
else:
    change = round(prediction - row['PM2.5'].iloc[0], 1) + 0   # + 0 avoids showing -0.0
    card5.metric('Predicted PM2.5, next hour', round(prediction, 1),
                 delta=change, delta_color='inverse', border=True)
    if pd.notna(row['target'].iloc[0]):
        st.sidebar.write('Actual PM2.5 one hour later: ' + str(round(row['target'].iloc[0], 1)))
    st.sidebar.caption('The arrow on the card shows the change from the current hour.')

# ---------- Row 2: pollutant trends | weather conditions ----------
left, right = st.columns(2)

with left.container(border=True):
    st.subheader('Pollutant trends')
    chosen = st.multiselect('Compare pollutants', pollutants, default=['PM2.5', 'PM10'])
    if chosen:
        st.line_chart(selected, x='Date', y=chosen)

with right.container(border=True):
    st.subheader('Weather conditions')
    weather_name = st.selectbox('Weather variable', weather, index=4)
    st.line_chart(selected, x='Date', y=weather_name)

# ---------- Row 3: weather vs pollution | actual vs predicted ----------
left, right = st.columns(2)

with left.container(border=True):
    st.subheader('Weather vs pollution')
    pollutant_name = st.selectbox('Pollutant', pollutants)
    st.scatter_chart(selected, x=weather_name, y=pollutant_name)
    st.write('Correlation:', round(selected[weather_name].corr(selected[pollutant_name]), 2))
    st.caption('Correlation shows an association only, not a cause.')

with right.container(border=True):
    st.subheader('Actual vs predicted PM2.5')
    # Only hours that have all the features and a measured next hour
    complete = selected.dropna(subset=features + ['target'])
    if complete.empty:
        st.info('No complete hours in this period.')
    else:
        result = pd.DataFrame({'Actual': complete['target'].values,
                               'Predicted': model.predict(complete[features]).clip(0)},
                              index=complete['Date'] + pd.Timedelta(hours=1))
        st.line_chart(result)
    if pd.Timestamp(start) < pd.Timestamp('2016-03-01'):
        st.caption('Part of this period was used to train or choose the model, so it looks better than real performance. The test period starts on 2016-03-01.')

# ---------- Row 4: statistics | model performance ----------
left, right = st.columns(2)

with left.container(border=True):
    st.subheader('Descriptive statistics')
    st.dataframe(selected[pollutants].describe().round(1))

with right.container(border=True):
    st.subheader('Model performance')
    st.dataframe(scores.round(3), hide_index=True)
    st.caption('Model used: ' + type(model).__name__ + '. Baseline = predict that the next hour equals the current hour.')
