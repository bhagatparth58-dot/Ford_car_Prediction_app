
import streamlit as st
import pandas as pd
import joblib 

model = joblib.load("LR_ford_car.pkl")
scaler = joblib.load("scaler.pkl")
encoded_columns = joblib.load("columns.pkl")

# Configure the Streamlit application by setting the page title
# and choosing a centered layout for a clean, user-friendly interface.
st.set_page_config(
    page_title="Ford Car Price Predictor",
    layout="centered"
)

# Create the app title
st.title(" Ford Car Price Predictor")
# Guide the user on how to use the application
st.write("Enter the car details below to predict its selling price.")

#INPUT FIELDS
year = st.number_input(
    "Manufacturing Year",
    min_value=1990,
    max_value=2025,
    value=2020
)

mileage = st.number_input(
    "Mileage",
    min_value=0,
    max_value=300000,
    value=50000
)

tax = st.number_input(
    "Road Tax",
    min_value=0,
    max_value=600,
    value=150
)

mpg = st.number_input(
    "MPG",
    min_value=0.0,
    max_value=100.0,
    value=50.0
)

engineSize = st.number_input(
    "Engine Size",
    min_value=0.0,
    max_value=10.0,
    value=2.0
)

# Using selectbox allows users to choose from predefined options,
# ensuring valid input, reducing errors, and improving the user experience.
transmission = st.selectbox(
    "Select Transmission",
    ["Automatic", "Manual", "Semi-Auto"]
)

fuelType = st.selectbox(
    "Select Fuel Type",
    ["Petrol", "Diesel", "Hybrid", "Electric", "Other"]
)

# Text input allows the user to enter the car model name manually.
model_name = st.text_input("Enter Car Model Name")

# Button is used to trigger the price prediction only after all inputs are provided.
predict_button = st.button("Predict Price")



# When the Predict Price button is clicked
if predict_button:

    # Create a DataFrame from user input
    input_data = pd.DataFrame({
        "model": [model_name],
        "year": [year],
        "transmission": [transmission],
        "mileage": [mileage],
        "fuelType": [fuelType],
        "tax": [tax],
        "mpg": [mpg],
        "engineSize": [engineSize]
    })

    # Display the original input data
    st.subheader("User Input Data")
    st.write(input_data)

    # Perform One-Hot Encoding
    input_encoded = pd.get_dummies(input_data)

    # Align the columns with the training columns
    input_encoded = input_encoded.reindex(columns=encoded_columns, fill_value=0)

    # Display the encoded data
    st.subheader("Encoded Input Data")
    st.write(input_encoded)

    
    # Select the numerical columns
    numeric_columns = ["year", "mileage", "tax", "mpg", "engineSize"]

    # Apply StandardScaler on numerical columns
    input_encoded[numeric_columns] = scaler.transform(input_encoded[numeric_columns])

    # Predict the car price
    prediction = model.predict(input_encoded)

    # Display the predicted price
    st.success(f"Predicted Car Price: £{prediction[0]:,.2f}")