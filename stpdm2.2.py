# dashboard.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("🔧 Predictive Maintenance Analytics Dashboard")
st.markdown("*Industrial Equipment Failure Prediction & Monitoring System*")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('dataset/PDMdataset.csv')
    df['date'] = pd.to_datetime(df['date'])
    return df

@st.cache_data
def create_features(df):
    # Device-level aggregation
    device_features = df.groupby('device').agg({
        'date': ['min', 'max', 'count'],
        'failure': 'max',
        'metric1': ['mean', 'std', 'max'],
        'metric2': ['mean', 'std', 'max'],
        'metric3': ['mean', 'std', 'max'],
        'metric4': ['mean', 'std', 'max'],
        'metric5': ['mean', 'std', 'max'],
        'metric6': ['mean', 'std', 'max'],
        'metric7': ['mean', 'std', 'max'],
        'metric8': ['mean', 'std', 'max'],
        'metric9': ['mean', 'std', 'max']
    }).reset_index()
    
    device_features.columns = ['device', 'first_seen', 'last_seen', 'record_count',
                               'failed', 
                               'm1_mean', 'm1_std', 'm1_max',
                               'm2_mean', 'm2_std', 'm2_max',
                               'm3_mean', 'm3_std', 'm3_max',
                               'm4_mean', 'm4_std', 'm4_max',
                               'm5_mean', 'm5_std', 'm5_max',
                               'm6_mean', 'm6_std', 'm6_max',
                               'm7_mean', 'm7_std', 'm7_max',
                               'm8_mean', 'm8_std', 'm8_max',
                               'm9_mean', 'm9_std', 'm9_max']
    
    device_features['days_active'] = (device_features['last_seen'] - device_features['first_seen']).dt.days
    return device_features

df = load_data()
device_df = create_features(df)

# Sidebar Filters
st.sidebar.header("📊 Dashboard Controls")

# Device type filter (based on device ID prefix)
device_types = df['device'].str[0].unique()
selected_type = st.sidebar.multiselect("Device Type", device_types, default=device_types)

# Date range filter
min_date = df['date'].min()
max_date = df['date'].max()
date_range = st.sidebar.date_input("Date Range", [min_date, max_date])

# Failure status filter
failure_filter = st.sidebar.selectbox("Device Status", ["All", "Failed Only", "Healthy Only"])

# Apply filters
filtered_df = df[df['device'].str[0].isin(selected_type)]
filtered_df = filtered_df[(filtered_df['date'] >= pd.to_datetime(date_range[0])) & 
                          (filtered_df['date'] <= pd.to_datetime(date_range[1]))]

if failure_filter == "Failed Only":
    failed_devices = device_df[device_df['failed'] == 1]['device'].tolist()
    filtered_df = filtered_df[filtered_df['device'].isin(failed_devices)]
elif failure_filter == "Healthy Only":
    healthy_devices = device_df[device_df['failed'] == 0]['device'].tolist()
    filtered_df = filtered_df[filtered_df['device'].isin(healthy_devices)]
device_df = create_features(filtered_df)
df['date'] = pd.to_datetime(df['date'])
device_df['first_seen'] = pd.to_datetime(device_df['first_seen']).dt.strftime('%m-%d-%Y')
device_df['last_seen'] = pd.to_datetime(device_df['last_seen']).dt.strftime('%m-%d-%Y')

# ==================== SECTION 1: KEY METRICS ====================
st.header("📈 Key Performance Indicators")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    total_devices = device_df.shape[0]
    st.metric("Total Devices", f"{total_devices:,}")

with col2:
    failed_devices = device_df['failed'].sum()
    st.metric("Failed Devices", failed_devices, delta=f"{(failed_devices/total_devices*100):.2f}%")

with col3:
    total_records = filtered_df.shape[0]
    st.metric("Total Records", f"{total_records:,}")

with col4:
    avg_days = device_df['days_active'].mean()
    st.metric("Avg Device Lifespan", f"{avg_days:.0f} days")

with col5:
    unique_dates = filtered_df['date'].nunique()
    st.metric("Monitoring Period", f"{unique_dates} days")

# ==================== SECTION 2: FAILURE ANALYSIS ====================
st.header("⚠️ Failure Analysis")

col1, col2 = st.columns(2)

with col1:
    # Failures over time
    failure_timeline = filtered_df[filtered_df['failure'] == 1].groupby('date').size().reset_index(name='failures')
    fig_failures = px.line(failure_timeline, x='date', y='failures',
                           title="Daily Failure Incidents",
                           labels={'date': 'Date', 'failures': 'Number of Failures'},
                           template='plotly_white')
    fig_failures.update_traces(line=dict(color='red', width=2))
    st.plotly_chart(fig_failures, use_container_width=True)

with col2:
    # Failures by device type
    device_df['device_type'] = device_df['device'].str[0]
    failure_by_type = device_df.groupby('device_type')['failed'].agg(['sum', 'count']).reset_index()
    failure_by_type['failure_rate'] = failure_by_type['sum'] / failure_by_type['count'] * 100
    fig_type = px.bar(failure_by_type, x='device_type', y='failure_rate',
                      title="Failure Rate by Device Type (%)",
                      labels={'device_type': 'Device Type', 'failure_rate': 'Failure Rate (%)'},
                      color='failure_rate',
                      color_continuous_scale='Reds',
                      template='plotly_white')
    st.plotly_chart(fig_type, use_container_width=True)

# ==================== SECTION 3: SENSOR TRENDS ====================
st.header("📊 Sensor Metrics Trends")

# Select device and metric for detailed analysis
selected_device = st.selectbox("Select Device for Detailed Analysis", 
                                device_df['device'].head(50).tolist())

# Get metrics columns
metric_cols = ['metric1', 'metric2', 'metric3', 'metric4', 'metric5', 
               'metric6', 'metric7', 'metric8', 'metric9']

selected_metrics = st.multiselect("Select Metrics to Display", metric_cols, default=['metric1', 'metric6'])

if selected_device and selected_metrics:
    device_data = filtered_df[filtered_df['device'] == selected_device].sort_values('date')
    
    # Create subplot for selected metrics
    fig = make_subplots(rows=len(selected_metrics), cols=1, 
                        shared_xaxes=True,
                        vertical_spacing=0.05,
                        subplot_titles=selected_metrics)
    
    for i, metric in enumerate(selected_metrics, 1):
        fig.add_trace(
            go.Scatter(x=device_data['date'], y=device_data[metric], 
                      mode='lines', name=metric,
                      line=dict(width=1.5)),
            row=i, col=1
        )
        
        # Highlight failure point
        failure_point = device_data[device_data['failure'] == 1]
        if not failure_point.empty:
            fig.add_trace(
                go.Scatter(x=failure_point['date'], y=failure_point[metric],
                          mode='markers', name=f'{metric} (Failure)',
                          marker=dict(size=12, color='red', symbol='x')),
                row=i, col=1
            )
    
    fig.update_layout(height=300*len(selected_metrics), 
                      title_text=f"Sensor Trends for Device {selected_device}",
                      template='plotly_white',
                      showlegend=True)
    fig.update_xaxes(title_text="Date", row=len(selected_metrics), col=1)
    st.plotly_chart(fig, use_container_width=True)
    
    # Device info
    dev_info = device_df[device_df['device'] == selected_device].iloc[0]
    st.info(f"📌 Device {selected_device} | Active: {dev_info['days_active']} days | "
            f"Failed: {'✅ Yes' if dev_info['failed'] == 1 else '❌ No'} | "
            f"Records: {int(dev_info['record_count'])}")

# ==================== SECTION 4: CORRELATION HEATMAP ====================
st.header("🔍 Feature Correlation Analysis")

# Calculate correlation matrix for metrics
corr_metrics = metric_cols + ['failure']
corr_matrix = filtered_df[corr_metrics].corr()

fig_corr = px.imshow(corr_matrix, 
                     text_auto=True, 
                     aspect="auto",
                     title="Correlation Between Sensor Metrics and Failure",
                     color_continuous_scale='RdBu_r',
                     template='plotly_white')
fig_corr.update_layout(height=500)
st.plotly_chart(fig_corr, use_container_width=True)

st.markdown("""
**Interpretation:** 
- Dark red indicates strong positive correlation
- Dark blue indicates strong negative correlation  
- Metrics with high correlation to 'failure' are key predictors for maintenance alerts
""")

# ==================== SECTION 5: DEVICE SURVIVAL ANALYSIS ====================
st.header("⏱️ Device Survival Analysis")

# Prepare survival data
survival_data = device_df[device_df['failed'] == 1].copy()
survival_data = survival_data.sort_values('days_active')

fig_survival = px.scatter(survival_data, x='days_active', y='failed',
                         size='record_count', color='device_type',
                         title="Device Lifespan Distribution (Failed Devices)",
                         labels={'days_active': 'Days Until Failure', 
                                 'record_count': 'Number of Records'},
                         template='plotly_white',
                         hover_data=['device'])
st.plotly_chart(fig_survival, use_container_width=True)

# ==================== SECTION 6: MACHINE LEARNING PREDICTION ====================
st.header("🤖 Predictive Model: Failure Risk Assessment")

# Prepare data for ML
ml_features = ['m1_mean', 'm1_std', 'm1_max',
               'm2_mean', 'm2_std', 'm2_max',
               'm3_mean', 'm3_std', 'm3_max',
               'm4_mean', 'm4_std', 'm4_max',
               'm5_mean', 'm5_std', 'm5_max',
               'm6_mean', 'm6_std', 'm6_max',
               'm7_mean', 'm7_std', 'm7_max',
               'm8_mean', 'm8_std', 'm8_max',
               'm9_mean', 'm9_std', 'm9_max',
               'days_active', 'record_count']

# Remove rows with NaN
ml_df = device_df[ml_features + ['failed']].dropna()
X = ml_df[ml_features]
y = ml_df['failed']

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Handle class imbalance
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
weight_dict = {0: class_weights[0], 1: class_weights[1]}

rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight=weight_dict)
rf_model.fit(X_train, y_train)

# Predictions
y_pred = rf_model.predict(X_test)
y_pred_proba = rf_model.predict_proba(X_test)[:, 1]

# Display model performance
col1, col2 = st.columns(2)

with col1:
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig_cm = px.imshow(cm, text_auto=True, 
                       labels=dict(x="Predicted", y="Actual", color="Count"),
                       x=['Healthy', 'Failure'], y=['Healthy', 'Failure'],
                       title="Confusion Matrix",
                       color_continuous_scale='Blues',
                       template='plotly_white')
    st.plotly_chart(fig_cm, use_container_width=True)

with col2:
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', 
                                 name=f'ROC Curve (AUC = {roc_auc:.3f})',
                                 line=dict(color='darkorange', width=2)))
    fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', 
                                 name='Random Classifier',
                                 line=dict(color='navy', width=1, dash='dash')))
    fig_roc.update_layout(title='ROC Curve', xaxis_title='False Positive Rate',
                         yaxis_title='True Positive Rate', template='plotly_white')
    st.plotly_chart(fig_roc, use_container_width=True)

# Feature Importance
st.subheader("🔑 Top Predictive Features")
feature_importance = pd.DataFrame({
    'feature': ml_features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False).head(15)

fig_importance = px.bar(feature_importance, x='importance', y='feature', 
                        orientation='h', title="Feature Importance for Failure Prediction",
                        labels={'importance': 'Importance Score', 'feature': 'Sensor Metric'},
                        template='plotly_white',
                        color='importance',
                        color_continuous_scale='Viridis')
fig_importance.update_layout(height=400)
st.plotly_chart(fig_importance, use_container_width=True)

# ==================== SECTION 7: AT-RISK DEVICES ====================
st.header("⚠️ High-Risk Devices - Immediate Attention Required")

# Predict risk for all devices
all_devices_ml = device_df[ml_features].dropna()
if not all_devices_ml.empty:
    risk_scores = rf_model.predict_proba(all_devices_ml)[:, 1]
    
    risk_df = device_df.loc[all_devices_ml.index, ['device', 'failed', 'days_active']].copy()
    risk_df['risk_score'] = risk_scores
    risk_df = risk_df[risk_df['failed'] == 0].sort_values('risk_score', ascending=False).head(10)
    
    if not risk_df.empty:
        fig_risk = px.bar(risk_df, x='device', y='risk_score',
                         title="Top 10 Devices at Risk of Failure",
                         labels={'risk_score': 'Predicted Failure Probability', 
                                 'device': 'Device ID'},
                         color='risk_score',
                         color_continuous_scale='Reds',
                         template='plotly_white',
                         text='risk_score')
        fig_risk.update_traces(texttemplate='%{text:.1%}', textposition='outside')
        st.plotly_chart(fig_risk, use_container_width=True)
        
        # Display as table
        st.subheader("📋 Risk Assessment Table")
        risk_df['risk_score'] = risk_df['risk_score'].apply(lambda x: f"{x:.1%}")
        risk_df['days_active'] = risk_df['days_active'].fillna(0).astype(int)
        st.dataframe(risk_df, use_container_width=True)
        
        st.warning("⚠️ **Action Required:** Consider scheduling preventive maintenance for devices with risk scores > 70%")
    else:
        st.info("No healthy devices found for risk assessment")
else:
    st.info("Insufficient data for risk prediction")

# ==================== SECTION 8: RECOMMENDATIONS ====================
st.header("💡 Actionable Recommendations")

st.markdown("""
### Based on Analysis Findings:

1. **Preventive Maintenance Schedule**
   - Schedule maintenance for devices with >70% predicted failure probability
   - Focus on device types with historically high failure rates

2. **Sensor Monitoring Priorities**
   - Priority metrics identified through feature importance analysis
   - Set alert thresholds at 2 standard deviations from normal operation

3. **Data Collection Improvements**
   - Increase monitoring frequency for high-risk devices
   - Add temperature and vibration sensors for critical equipment

4. **Cost-Benefit Analysis**
   - Estimated savings from preventing one failure: $X
   - Maintenance cost per device: $Y
   - Recommended threshold: Risk score > 70% for immediate action
""")

# Footer
st.markdown("---")
st.markdown("*Dashboard built for Predictive Maintenance Analytics | Data-driven equipment monitoring*")