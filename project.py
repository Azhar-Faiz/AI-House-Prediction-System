import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pyttsx3
import plotly.graph_objects as go

# 🚀 Voice output function
def speak(text):
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.setProperty('volume', 1.0)
    engine.say(text)
    engine.runAndWait()

# -------------------- Colony Mapping --------------------
COLONY_LIST = ['None', 'FDA City', 'WAPDA City', 'Paradise Valley', 'WAPDA Town', 'Eden Garden', 'Amir Town', 'Eden Valley']
COLONY_MAP = {name: idx for idx, name in enumerate(COLONY_LIST)}

# -------------------- Load Dataset --------------------
@st.cache_data
def load_data():
    df = pd.read_csv("train.csv")
    return df

# -------------------- Preprocess Data --------------------
def preprocess_data(df):
    df['Colony'] = df['Colony'].fillna('None')
    df['AreaType'] = df['AreaType'].fillna('Rural')
    df['GrLivArea'] = df['1stFlrSF'] + df['2ndFlrSF']

    features = ['LotArea', 'OverallQual', 'YearBuilt', 'YearRemodAdd',
                '1stFlrSF', '2ndFlrSF', 'GrLivArea', 'FullBath', 'HalfBath',
                'TotRmsAbvGrd', 'GarageCars', 'GarageArea',
                'OpenPorchSF', 'TotalBeds', 'Sofa set', 'AC', 'Table', 
                'solar(plates)', 'GasConnection', 'AreaType', 'Colony']

    df = df[features + ['SalePrice']].dropna()
    df['GasConnection'] = df['GasConnection'].map({'yes': 1, 'no': 0})
    df['AreaType'] = df['AreaType'].map({'Rural': 0, 'Urban': 1})
    df['Colony'] = df['Colony'].map(COLONY_MAP)

    X = df.drop('SalePrice', axis=1)
    y = df['SalePrice']
    return X, y, df, features

# -------------------- Train Model --------------------
@st.cache_data
def train_model(X, y):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model
# -------------------- Floor Plan with Additional Features --------------------
def draw_floorplan(user_input):
    fig, ax = plt.subplots(figsize=(10, 10))
    scale = 100
    first_width = user_input['1stFlrSF'] // scale
    garage_width = user_input['GarageArea'] // scale if user_input['GarageCars'] > 0 else 0
    
    # Main Structure
    ax.add_patch(patches.Rectangle((0, 0), first_width, 10, color='#FFD700'))
    ax.text(0, 10.5, f"1st Floor: {user_input['1stFlrSF']} sq ft", ha='left', va='bottom', fontsize=8)

    # Second Floor
    if user_input['2ndFlrSF'] > 0:
        second_width = user_input['2ndFlrSF'] // scale
        ax.add_patch(patches.Rectangle((2, 12), second_width, 8, color='#87CEEB'))
        ax.text(2, 20.5, f"2nd Floor: {user_input['2ndFlrSF']} sq ft", ha='left', va='bottom', fontsize=8)

    # Garage
    if user_input['GarageCars'] > 0:
        garage_x = first_width + 3
        ax.add_patch(patches.Rectangle((garage_x, 2), garage_width, 6, color='#808080'))
        ax.text(garage_x, 8.5, f"Garage: {user_input['GarageArea']} sq ft", ha='left', va='bottom', fontsize=8)

    # Additional Features Section
    amenities_x = max(first_width + garage_width + 5, 30)
    amenities_y = 5
    ax.text(amenities_x, amenities_y + 8, "Amenities", fontsize=10, weight='bold')
    
    # AC Units
    if user_input['AC'] > 0:
        ax.add_patch(patches.Rectangle((amenities_x, amenities_y), 3, 2, color='#00BFFF'))
        ax.text(amenities_x + 1.5, amenities_y + 1, 
                f"AC: {user_input['AC']}", ha='center', va='center', color='white')

    # Solar Plates
    if user_input['solar(plates)'] > 0:
        ax.add_patch(patches.Circle((amenities_x + 5, amenities_y + 1), 1, color='#FFD700'))
        ax.text(amenities_x + 5, amenities_y + 1, 
                f"{user_input['solar(plates)']}", ha='center', va='center', color='black')

    # Sofa Sets
    if user_input['Sofa set'] > 0:
        ax.add_patch(patches.Rectangle((amenities_x, amenities_y - 4), 3, 2, color='#8B4513'))
        ax.text(amenities_x + 1.5, amenities_y - 3, 
                f"Sofas: {user_input['Sofa set']}", ha='center', va='center', color='white')

    # Tables
    if user_input['Table'] > 0:
        ax.add_patch(patches.Circle((amenities_x + 5, amenities_y - 3), 1, color='#A9A9A9'))
        ax.text(amenities_x + 5, amenities_y - 3, 
                f"{user_input['Table']}", ha='center', va='center', color='black')

    # Beds
    ax.add_patch(patches.Rectangle((amenities_x, amenities_y - 8), 3, 2, color='#FF6347'))
    ax.text(amenities_x + 1.5, amenities_y - 7, 
            f"Beds: {user_input['TotalBeds']}", ha='center', va='center', color='white')

    # Gas Connection
    gas_symbol = '✔' if user_input['GasConnection'] else '✖'
    gas_color = '#32CD32' if user_input['GasConnection'] else '#FF0000'
    ax.text(amenities_x + 5, amenities_y - 7, gas_symbol, 
            color=gas_color, fontsize=20, ha='center', va='center')

    # Base Information
    ax.text(0, -3, 
            f"Rooms: {user_input['TotRmsAbvGrd']}, Bathrooms: {user_input['FullBath']} Full + {user_input['HalfBath']} Half", 
            fontsize=9)
    
    ax.set_xlim(0, amenities_x + 10)
    ax.set_ylim(-10, 25)
    ax.set_aspect('equal')
    ax.axis('off')

    # Enhanced Legend
    legend_handles = [
        patches.Patch(color='#FFD700', label='1st Floor'),
        patches.Patch(color='#87CEEB', label='2nd Floor'),
        patches.Patch(color='#808080', label='Garage'),
        patches.Patch(color='#00BFFF', label='AC Units'),
        patches.Patch(color='#FFD700', label='Solar Plates'),
        patches.Patch(color='#8B4513', label='Sofa Sets'),
        patches.Patch(color='#A9A9A9', label='Tables'),
        patches.Patch(color='#FF6347', label='Beds'),
        patches.Patch(color='#32CD32', label='Gas Connected'),
    ]
    ax.legend(handles=legend_handles, loc='upper right', fontsize=8)

    return fig
# -------------------- Enhanced 3D Visualization --------------------
def create_3d_house(user_input):
    fig = go.Figure()

    # Calculate dimensions
    flr1_size = np.sqrt(user_input['1stFlrSF'])
    flr2_size = np.sqrt(user_input['2ndFlrSF']) if user_input['2ndFlrSF'] > 0 else 0
    garage_size = np.sqrt(user_input['GarageArea']) if user_input['GarageCars'] > 0 else 0

    # First Floor
    fig.add_trace(go.Mesh3d(
        x=[0, flr1_size, flr1_size, 0],
        y=[0, 0, flr1_size, flr1_size],
        z=[0, 0, 0, 0],
        color='#FFD700',
        opacity=0.8,
        name='1st Floor'
    ))

    # First Floor Area Label
    fig.add_trace(go.Scatter3d(
        x=[flr1_size/2],
        y=[flr1_size/2],
        z=[0.5],
        mode='text',
        text=[f"1st Floor: {user_input['1stFlrSF']} sqft"],
        textfont=dict(color='black', size=12),
        showlegend=False
    ))

    # Second Floor
    if user_input['2ndFlrSF'] > 0:
        fig.add_trace(go.Mesh3d(
            x=[0, flr2_size, flr2_size, 0],
            y=[0, 0, flr2_size, flr2_size],
            z=[flr1_size/2, flr1_size/2, flr1_size/2, flr1_size/2],
            color='#87CEEB',
            opacity=0.7,
            name='2nd Floor'
        ))

        # Second Floor Area Label
        fig.add_trace(go.Scatter3d(
            x=[flr2_size/2],
            y=[flr2_size/2],
            z=[flr1_size/2 + 0.5],
            mode='text',
            text=[f"2nd Floor: {user_input['2ndFlrSF']} sqft"],
            textfont=dict(color='black', size=12),
            showlegend=False
        ))

    # Garage
    if user_input['GarageCars'] > 0:
        fig.add_trace(go.Mesh3d(
            x=[flr1_size+1, flr1_size+1+garage_size, flr1_size+1+garage_size, flr1_size+1],
            y=[0, 0, garage_size, garage_size],
            z=[0, 0, 0, 0],
            color='#808080',
            opacity=0.6,
            name='Garage'
        ))

        # Garage Area Label
        fig.add_trace(go.Scatter3d(
            x=[flr1_size+1 + garage_size/2],
            y=[garage_size/2],
            z=[0.5],
            mode='text',
            text=[f"Garage: {user_input['GarageArea']} sqft"],
            textfont=dict(color='white', size=12),
            showlegend=False
        ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(showbackground=False),
            yaxis=dict(showbackground=False),
            zaxis=dict(showbackground=False),
            aspectmode='manual',
            aspectratio=dict(x=1, y=1, z=0.5)
        ),
        margin=dict(l=0, r=0, b=0, t=0),
        height=600
    )
    return fig

def main():
    st.set_page_config(page_title="House Price Predictor", layout="wide", page_icon="🏠")

    df = load_data()
    X, y, processed_df, feature_order = preprocess_data(df)
    model = train_model(X, y)

    st.title("🏠 AI-Powered House Price Prediction System")

    with st.sidebar:
        st.header("⚙ Settings")
        theme = st.selectbox("Choose Theme", ["Light", "Dark"], index=0)
        plt.style.use("dark_background" if theme == "Dark" else "default")

        st.header("🏠 House Features")
        user_input = {
            'LotArea': st.number_input('Lot Area (sq ft)', 1000, 200000, 8450),
            'OverallQual': st.slider('Overall Quality (1–10)', 1, 10, 7),
            'YearBuilt': st.slider('Year Built', 1870, 2022, 2003),
            'YearRemodAdd': st.slider('Year Remodeled', 1950, 2022, 2003),
            '1stFlrSF': st.number_input('1st Floor Area (sq ft)', 300, 3000, 856),
            '2ndFlrSF': st.number_input('2nd Floor Area (sq ft)', 0, 3000, 854),
            'FullBath': st.slider('Full Bathrooms', 0, 6, 2),
            'HalfBath': st.slider('Half Bathrooms', 0, 4, 1),
            'TotRmsAbvGrd': st.slider('Total Rooms Above Ground', 2, 15, 8),
            'GarageCars': st.slider('Garage Capacity (cars)', 0, 5, 2),
            'GarageArea': st.number_input('Garage Area (sq ft)', 0, 1500, 548),
            'OpenPorchSF': st.number_input('Open Porch Area (sq ft)', 0, 1000, 61),
            'TotalBeds': st.slider('Total Beds', 1, 10, 3),
            'AreaType': st.selectbox('Area Type', ['Urban', 'Rural']),
            'Sofa set': st.slider('Sofa Sets', 0, 7, 0),
            'AC': st.slider('Number of ACs', 0, 7, 1),
            'Table': st.slider('Tables', 0, 7, 1),
            'solar(plates)': st.slider('Solar Plates', 0, 10, 0),
            'GasConnection': st.selectbox('Gas Connection', ['yes', 'no']),
        }

        colony_choice = st.selectbox('Colony', COLONY_LIST[1:]) if user_input['AreaType'] == 'Urban' else 'None'
        user_input['Colony'] = COLONY_MAP[colony_choice]
        user_input['GasConnection'] = 1 if user_input['GasConnection'] == 'yes' else 0
        user_input['AreaType'] = 1 if user_input['AreaType'] == 'Urban' else 0
        user_input['GrLivArea'] = user_input['1stFlrSF'] + user_input['2ndFlrSF']

        if st.button("🔮 Predict Price"):
            input_df = pd.DataFrame([[user_input[feature] for feature in feature_order]], columns=feature_order)
            prediction = model.predict(input_df)[0]
            st.session_state.prediction = prediction
            st.success(f"🎯 Estimated House Price: PKR {prediction:,.2f}")
            speak(f"The estimated house price is approximately {int(prediction):,} Pakistani Rupees.")

    if 'prediction' in st.session_state:
        st.success(f"### Predicted House Price: PKR{st.session_state.prediction:,.2f}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Floor Plan", "3D Visualization", "Data Insights", "Data Tables", "Model Performance"])

    with tab1:
        st.header("🏡 Original Floor Plan")
        st.pyplot(draw_floorplan(user_input))

    with tab2:
        st.header("🌟 3D House Visualization")
        st.plotly_chart(create_3d_house(user_input), use_container_width=True)

    with tab3:
        st.header("📈 Data Analysis")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Feature Importance")
            importance = model.feature_importances_
            feat_importance = pd.Series(importance, index=X.columns)
            fig, ax = plt.subplots(figsize=(10, 6))
            feat_importance.sort_values().plot(kind='barh', color='skyblue', ax=ax)
            st.pyplot(fig)

        with col2:
            st.subheader("Feature Correlations")
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(processed_df.corr(), annot=True, fmt=".1f", 
                        cmap="coolwarm" if theme == "Dark" else "viridis", ax=ax)
            st.pyplot(fig)

    with tab4:
        st.header("📋 Data Tables")
        st.subheader("Processed Dataset Preview")
        st.dataframe(processed_df.head(20), height=500)
        
        st.subheader("Statistical Summary")
        st.dataframe(processed_df.describe(), height=500)

    with tab5:
        st.header("📊 Model Performance")
        
        # Calculate predictions and metrics
        predictions = model.predict(X)
        mae = mean_absolute_error(y, predictions)
        r2 = r2_score(y, predictions)
        
        # Performance Metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Mean Absolute Error (MAE)", f"PKR {mae:,.2f}")
        with col2:
            st.metric("R² Score", f"{r2:.3f}")
        with col3:
            st.metric("Sample Size", f"{len(processed_df):,} houses")
        
        # Actual vs Predicted Plot
        st.subheader("Actual vs Predicted Prices")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(x=y, y=predictions, alpha=0.6, color='#4CAF50', ax=ax)
        ax.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
        ax.set_xlabel("Actual Prices")
        ax.set_ylabel("Predicted Prices")
        ax.set_title("Prediction Accuracy")
        st.pyplot(fig)
        
        # Residual Plot
        st.subheader("Residual Analysis")
        fig, ax = plt.subplots(figsize=(10, 6))
        residuals = y - predictions
        sns.histplot(residuals, kde=True, color='#2196F3', ax=ax)
        ax.axvline(0, color='red', linestyle='--')
        ax.set_xlabel("Prediction Errors")
        ax.set_title("Error Distribution")
        st.pyplot(fig)

if __name__ == '__main__':
    main()


#   E:
#   cd E:\programs\onedrive\Desktop\HCI_Project
#   streamlit run project.py