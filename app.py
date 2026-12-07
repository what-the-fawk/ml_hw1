import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from io import BytesIO

st.set_page_config(page_title="Car Price Predictor", layout="wide")

@st.cache_resource
def load_model():
    with open('best_model.pickle', 'rb') as f:
        return pickle.load(f)

model_data = load_model()
model = model_data['model']
preprocessor = model_data['preprocessor']

st.title("Car Price Prediction App")
st.markdown("Predict car prices using machine learning")

page = st.sidebar.radio("Navigation", ["EDA", "Predict", "Model Weights"])

if page == "EDA":
    st.header("Exploratory Data Analysis")

    @st.cache_data
    def load_data():
        df_train = pd.read_csv('https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv')
        return df_train
    
    df = load_data()
    
    st.subheader("Dataset Overview")
    st.write(f"**Shape:** {df.shape}")
    st.dataframe(df.head())

    st.subheader("Price Distribution")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df['selling_price'], bins=50, ax=ax)
    ax.set_xlabel('Selling Price')
    ax.set_ylabel('Count')
    st.pyplot(fig)

    st.subheader("Price by Transmission Type")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df, x='transmission', y='selling_price', showfliers=False, ax=ax)
    ax.set_title('Price Distribution by Transmission')
    st.pyplot(fig)

    st.subheader("Feature Correlations")
    num_cols = df.select_dtypes(include='number').columns
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
    st.pyplot(fig)

    st.subheader("Year vs Price")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(data=df, x='year', y='selling_price', alpha=0.3, ax=ax)
    ax.set_xlabel('Year')
    ax.set_ylabel('Selling Price')
    st.pyplot(fig)

elif page == "Predict":
    st.header("Predict Car Price")

    st.subheader("Option 1: Upload CSV")
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    if uploaded_file:
        df_new = pd.read_csv(uploaded_file)
        st.write("Uploaded data:")
        st.dataframe(df_new.head())
        
        if st.button("Predict Prices"):
            # Apply preprocessing and prediction
            predictions = model.predict(df_new)
            df_new['predicted_price'] = predictions
            st.write("Predictions:")
            st.dataframe(df_new)
            
            # Download results
            csv = df_new.to_csv(index=False)
            st.download_button("Download Results", csv, "predictions.csv", "text/csv")
    
    # Option 2: Manual input
    st.subheader("Option 2: Manual Input")
    
    # Create input fields for each feature
    col1, col2 = st.columns(2)
    
    with col1:
        year = st.number_input("Year", min_value=1990, max_value=2024, value=2015)
        km_driven = st.number_input("KM Driven", value=50000)
        fuel = st.selectbox("Fuel", ['petrol', 'diesel', 'cng', 'lpg', 'electric'])
        seller_type = st.selectbox("Seller Type", ['individual', 'dealer', 'trustmark dealer'])
        transmission = st.selectbox("Transmission", ['manual', 'automatic'])
    
    with col2:
        owner = st.selectbox("Owner", ['first owner', 'second owner', 'third owner', 'fourth owner', 'fifth owner'])
        mileage = st.number_input("Mileage (km/kg or km/l)", value=15.0)
        engine = st.number_input("Engine (CC)", value=1200)
        max_power = st.number_input("Max Power (bhp)", value=80.0)
        seats = st.number_input("Seats", value=5)
        name = st.text_input("Car Name (brand model)", value="maruti swift")
    
    if st.button("Predict"):
        # Create DataFrame from inputs
        input_data = pd.DataFrame([{
            'year': year,
            'km_driven': km_driven,
            'fuel': fuel,
            'seller_type': seller_type,
            'transmission': transmission,
            'owner': owner,
            'mileage': mileage,
            'engine': engine,
            'max_power': max_power,
            'seats': seats,
            'name': name,
            'torque': '190@4000',  # default value
            'max_torque_rpm': 4000
        }])
        
        # Apply feature engineering
        input_data['year_sq'] = (input_data['year'] - 2010) ** 2
        input_data['brand_model'] = input_data['name'].str.lower().str.split().str[:2].str.join(' ')
        
        # Predict
        prediction = model.predict(input_data)
        
        st.success(f"**Predicted Price: ₹{prediction[0]:,.0f}**")

# ============ MODEL WEIGHTS PAGE ============
elif page == "Model Weights":
    st.header("Model Coefficients")
    
    # Get coefficients from the model
    if hasattr(model, 'coef_'):
        coef = model.coef_
        
        # Get feature names (you may need to extract these from your preprocessor)
        try:
            feature_names = preprocessor.get_feature_names_out()
        except:
            feature_names = [f"Feature {i}" for i in range(len(coef))]
        
        # Create DataFrame
        coef_df = pd.DataFrame({
            'Feature': feature_names,
            'Coefficient': coef
        })
        
        # Sort by absolute value
        coef_df['Abs_Coefficient'] = coef_df['Coefficient'].abs()
        coef_df = coef_df.sort_values('Abs_Coefficient', ascending=False)

        st.subheader("Top 20 Most Important Features")
        st.dataframe(coef_df.head(20))
    
        fig, ax = plt.subplots(figsize=(12, 8))
        top_features = coef_df.head(20)
        colors = ['red' if x < 0 else 'green' for x in top_features['Coefficient']]
        ax.barh(top_features['Feature'], top_features['Coefficient'], color=colors)
        ax.set_xlabel('Coefficient Value')
        ax.set_title('Top 20 Feature Coefficients')
        ax.axvline(x=0, color='black', linestyle='--')
        plt.tight_layout()
        st.pyplot(fig)
    
        st.subheader("Coefficient Statistics")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Features", len(coef))
        col2.metric("Non-zero Features", np.count_nonzero(coef))
        col3.metric("Max Absolute Coefficient", f"{coef_df['Abs_Coefficient'].max():.2f}")
    else:
        st.warning("Model does not have coefficients attribute")