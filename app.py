
# ============================================
# USED CAR PRICE PREDICTION
# STREAMLIT APPLICATION
# ============================================

# Step 1: Import required libraries

import streamlit as st
import pandas as pd
import joblib


# Step 2: Configure the Streamlit page

st.set_page_config(
    page_title="Used Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)


# Step 3: Load the trained model

model = joblib.load("car_price_model.pkl")


# Step 4: Application title

st.title("🚗 Used Car Price Prediction")

st.write(
    "This application predicts the approximate selling price "
    "of a used car using Linear Regression."
)

st.divider()


# Step 5: Accept user inputs

st.subheader("Enter Car Details")


# Input 1: Car Age

car_age = st.number_input(
    "Car Age (Years)",
    min_value=0,
    max_value=50,
    value=5,
    step=1
)


# Input 2: Kilometers Driven

kilometers_driven = st.number_input(
    "Kilometers Driven",
    min_value=0,
    max_value=1000000,
    value=50000,
    step=1000
)


# Input 3: Mileage

mileage = st.number_input(
    "Mileage (km/l)",
    min_value=1.0,
    max_value=100.0,
    value=18.0,
    step=0.5
)


# Step 6: Create prediction button

if st.button("Predict Car Price"):

    # Prepare input data

    input_data = pd.DataFrame(
        [[car_age, kilometers_driven, mileage]],
        columns=[
            'Car_Age',
            'Kilometers_Driven',
            'Mileage'
        ]
    )

    # Predict car price

    predicted_price = model.predict(input_data)[0]

    # Step 7: Display predicted price

    st.success(
        f"Estimated Car Price: ₹{predicted_price:.2f} Lakhs"
    )

    # Display price in rupees

    price_in_rupees = predicted_price * 100000

    st.write(
        f"Approximate Price in Rupees: ₹{price_in_rupees:,.0f}"
    )

    # Display entered details

    st.subheader("Entered Car Details")

    st.write("Car Age:", car_age, "Years")

    st.write(
        "Kilometers Driven:",
        f"{kilometers_driven:,}",
        "km"
    )

    st.write("Mileage:", mileage, "km/l")


# Step 8: Display information

st.divider()

st.caption(
    "This application uses a Linear Regression model "
    "trained on the provided educational dataset."
)

st.warning(
    "The predicted price is an estimate. Actual used-car "
    "prices may vary depending on the car's condition, "
    "brand, model, and market demand."
)
