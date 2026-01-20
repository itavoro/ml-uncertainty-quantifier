import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
from datetime import datetime, timedelta
import numpy as np
from sqlalchemy import create_engine
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="ML Uncertainty System",
    page_icon="🎯",
    layout="wide"
)

@st.cache_resource
def get_db_connection():
    db_host = os.getenv('POSTGRES_HOST', 'localhost')
    db_port = os.getenv('POSTGRES_PORT', '5432')
    db_name = os.getenv('POSTGRES_DB', 'ml_system')
    db_user = os.getenv('POSTGRES_USER', 'mluser')
    db_pass = os.getenv('POSTGRES_PASSWORD', 'mlpassword')
    
    return create_engine(f"postgresql://{db_user}:{db_pass}@{db_host}:{db_port}/{db_name}")

def get_predictions_data():
    engine = get_db_connection()
    query = """
    SELECT * FROM predictions 
    ORDER BY processed_at DESC 
    LIMIT 1000
    """
    return pd.read_sql(query, engine)

def call_api(features, model_type="ensemble"):
    try:
        response = requests.post(
            "http://localhost:8000/predict",
            json={
                "features": features,
                "return_uncertainty": True,
                "model_type": model_type
            },
            timeout=10
        )
        return response.json()
    except Exception as e:
        st.error(f"API Error: {e}")
        return None

st.title("🎯 ML Uncertainty Quantification System")

tab1, tab2, tab3, tab4 = st.tabs(["Dashboard", "Predictions", "Monitoring", "Model Testing"])

with tab1:
    st.header("System Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    try:
        health = requests.get("http://localhost:8000/health").json()
        
        with col1:
            st.metric("Status", health['status'].upper())
        with col2:
            st.metric("Uptime", f"{health['uptime_seconds']:.0f}s")
        with col3:
            st.metric("Total Requests", health['total_requests'])
        with col4:
            st.metric("Models Loaded", len(health['models_loaded']))
    
    except:
        st.error("Cannot connect to API")
    
    st.subheader("Recent Predictions")
    
    try:
        df = get_predictions_data()
        
        if not df.empty:
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.histogram(
                    df,
                    x='uncertainty',
                    nbins=50,
                    title="Uncertainty Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.scatter(
                    df,
                    x='meta_reliability',
                    y='uncertainty',
                    color='meta_confidence',
                    title="Reliability vs Uncertainty"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            fig = px.line(
                df.tail(100),
                y='latency_ms',
                title="Prediction Latency Over Time"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    except Exception as e:
        st.warning(f"No prediction data available: {e}")

with tab2:
    st.header("Prediction History")
    
    try:
        df = get_predictions_data()
        
        if not df.empty:
            st.dataframe(
                df[['request_id', 'timestamp', 'uncertainty', 'meta_reliability', 'latency_ms']],
                use_container_width=True
            )
            
            st.subheader("Statistics")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Avg Uncertainty", f"{df['uncertainty'].mean():.4f}")
            with col2:
                st.metric("Avg Reliability", f"{df['meta_reliability'].mean():.4f}")
            with col3:
                st.metric("Avg Latency", f"{df['latency_ms'].mean():.2f}ms")
    
    except Exception as e:
        st.error(f"Error loading predictions: {e}")

with tab3:
    st.header("System Monitoring")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Performance")
        
        try:
            df = get_predictions_data()
            
            if not df.empty:
                uncertainty_bins = pd.cut(df['uncertainty'], bins=5)
                reliability_by_uncertainty = df.groupby(uncertainty_bins)['meta_reliability'].mean()
                
                fig = go.Figure(data=[
                    go.Bar(x=reliability_by_uncertainty.index.astype(str), y=reliability_by_uncertainty.values)
                ])
                fig.update_layout(title="Reliability by Uncertainty Range")
                st.plotly_chart(fig, use_container_width=True)
        
        except Exception as e:
            st.warning(f"No monitoring data: {e}")
    
    with col2:
        st.subheader("Latency Analysis")
        
        try:
            df = get_predictions_data()
            
            if not df.empty:
                percentiles = df['latency_ms'].quantile([0.5, 0.95, 0.99])
                
                st.metric("P50 Latency", f"{percentiles[0.5]:.2f}ms")
                st.metric("P95 Latency", f"{percentiles[0.95]:.2f}ms")
                st.metric("P99 Latency", f"{percentiles[0.99]:.2f}ms")
        
        except Exception as e:
            st.warning(f"No latency data: {e}")

with tab4:
    st.header("Test Model")
    
    model_type = st.selectbox("Model Type", ["ensemble", "mc_dropout", "conformal"])
    
    n_features = st.slider("Number of Features", 10, 256, 128)
    
    if st.button("Generate Random Features"):
        st.session_state.test_features = np.random.randn(n_features).tolist()
    
    if 'test_features' in st.session_state:
        st.text_area("Features", str(st.session_state.test_features[:10]) + "...", height=100)
        
        if st.button("Predict"):
            with st.spinner("Making prediction..."):
                result = call_api(st.session_state.test_features, model_type)
                
                if result:
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Prediction", result['prediction'][0] if result['prediction'] else "N/A")
                    
                    with col2:
                        if result['uncertainties']:
                            uncertainty = result['uncertainties'][model_type]['uncertainty']
                            st.metric("Uncertainty", f"{uncertainty:.4f}")
                    
                    with col3:
                        st.metric("Latency", f"{result['latency_ms']:.2f}ms")
                    
                    if result.get('meta_reliability'):
                        st.success(f"Meta Reliability: {result['meta_reliability']:.4f}")
                        st.info(f"Meta Confidence: {result['meta_confidence']:.4f}")
