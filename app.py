import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Bangalore Apartment Predictor & Analytics",
    page_icon="🏢",
    layout="wide"
)


# --- CACHED DATA & MODEL LOADING ---
@st.cache_resource
def load_model():
    try:
        return joblib.load('apartment_model.pkl')
    except FileNotFoundError:
        return None


@st.cache_data
def load_data():
    # Load and clean data for visualizations
    df = pd.read_csv('appartment_cleaned.csv')
    df = df.dropna(subset=['price_value'])
    df['Area'] = df['bulit_area'].fillna(df['super_bulit_area']).fillna(df['carpet_area'])
    df = df.dropna(subset=['Area'])

    # Clean string formatting for better charts
    df['zone'] = df['zone'].str.capitalize()
    df['luxury_category'] = df['luxury_category'].fillna('Unknown').str.capitalize()
    return df


model = load_model()
df = load_data()

# --- APP HEADER ---
st.title("🏢 Bangalore Apartment Hub")
st.markdown("Estimate prices and analyze market trends based on real dataset statistics.")

# --- TABS CONFIGURATION ---
tab1, tab2 = st.tabs(["💰 Price Predictor", "📊 Data Analysis & Visualizations"])

# ==========================================
# TAB 1: PRICE PREDICTOR
# ==========================================
with tab1:
    if model is None:
        st.error("Model file not found. Please run 'train_model.py' in your backend first.")
    else:
        st.header("Predict Apartment Price")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Property Details")
            zone = st.selectbox("Zone / Sector", options=['east', 'west', 'north', 'south'],
                                format_func=lambda x: x.capitalize())
            bhk = st.number_input("Number of Bedrooms (BHK)", min_value=1, max_value=10, value=2, step=1)
            area = st.number_input("Built Up Area (sq.ft.)", min_value=300, max_value=10000, value=1200, step=50)

        with col2:
            st.subheader("Property Status & Facilities")
            status = st.selectbox(
                "Construction Status",
                options=['Under Construction', 'New Property', 'Relatively New', 'Ready to Move']
            )
            luxury = st.selectbox(
                "Facility / Luxury Category",
                options=['low', 'medium', 'high'], format_func=lambda x: x.capitalize()
            )

        st.divider()

        if st.button("Predict Estimated Price", type="primary"):
            input_data = pd.DataFrame({
                'zone': [zone.lower()],
                'Area': [area],
                'bhk_type': [bhk],
                'construction_status': [status],
                'luxury_category': [luxury.lower()]
            })

            prediction = model.predict(input_data)[0]
            st.success("Analysis Complete!")

            # Formatting Price (Assuming CSV prices are in Crores, e.g., 1.5 = 1.5 Cr)
            if prediction < 1.0:
                price_lakhs = prediction * 100
                st.metric(label="Estimated Market Value", value=f"₹ {price_lakhs:.2f} Lakhs")
            else:
                st.metric(label="Estimated Market Value", value=f"₹ {prediction:.2f} Crores")

# ==========================================
# TAB 2: DATA ANALYSIS & VISUALIZATION
# ==========================================
with tab2:
    st.header("Market Insights")
    st.markdown("Explore the underlying data trends driving Bangalore's real estate market.")

    # --- Chart 1: Price vs. Area Scatter Plot (Full Width) ---
    st.subheader("1. Relationship between Area and Price")
    fig_scatter = px.scatter(
        df, x='Area', y='price_value', color='zone',
        hover_data=['bhk_type', 'construction_status', 'luxury_category'],
        labels={'price_value': 'Price (in Crores)', 'Area': 'Built-up Area (sq.ft)', 'zone': 'Zone'},
        title="Price vs. Area Distribution (Segmented by Zone)",
        opacity=0.7
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.divider()

    # --- Split remaining charts into 2 columns ---
    col3, col4 = st.columns(2)

    with col3:
        # Chart 2: Average Price by Zone
        st.subheader("2. Average Price by Zone")
        zone_avg_price = df.groupby('zone')['price_value'].mean().reset_index()
        fig_bar1 = px.bar(
            zone_avg_price, x='zone', y='price_value', color='zone',
            labels={'price_value': 'Average Price (Crores)', 'zone': 'Zone'},
            text_auto='.2f'
        )
        st.plotly_chart(fig_bar1, use_container_width=True)

        # Chart 3: Market Share by BHK Type
        st.subheader("3. Property Distribution by BHK")
        bhk_counts = df['bhk_type'].value_counts().reset_index()
        bhk_counts.columns = ['BHK Type', 'Count']
        fig_pie = px.pie(
            bhk_counts, names='BHK Type', values='Count',
            hole=0.4, title="BHK Market Share"
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_pie, use_container_width=True)

    with col4:
        # Chart 4: Price Spread by Construction Status
        st.subheader("4. Price Spread by Construction Status")
        fig_box = px.box(
            df, x='construction_status', y='price_value', color='construction_status',
            labels={'price_value': 'Price (Crores)', 'construction_status': 'Status'}
        )
        st.plotly_chart(fig_box, use_container_width=True)

        # Chart 5: Luxury Category Distribution
        st.subheader("5. Luxury Category Availability")
        lux_counts = df['luxury_category'].value_counts().reset_index()
        lux_counts.columns = ['Luxury Category', 'Total Properties']
        fig_bar2 = px.bar(
            lux_counts, x='Luxury Category', y='Total Properties', color='Luxury Category',
            text_auto=True
        )
        st.plotly_chart(fig_bar2, use_container_width=True)