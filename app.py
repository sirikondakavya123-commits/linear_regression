import streamlit as st
import pickle
import numpy as np

# BACKGROUND COLOR

st.markdown("""
<style>
.stApp {
    background: linear-gradient(
        135deg,
        #ffecd2,
        #fcb69f,
        #a1c4fd,
        #c2e9fb
    );
}
</style>
""", unsafe_allow_html=True)

# LOAD MODEL

model = pickle.load(open("model.pkl", "rb"))

# LOAD SCALER

scaler = pickle.load(open("scaler.pkl", "rb"))

# TITLE

st.title("Ames Housing Price Prediction")

st.write("Enter House Details")

# USER INPUTS
'''Larger living area usually means:
bigger house
more rooms
higher price
So it strongly affects:
SalePrice'''
gr_liv_area = st.number_input(
    "Ground Living Area",
    min_value=500,
    max_value=5000,
    value=1500
)

#It is a rating given to the house quality. Higher quality usually means:
#better materials
overall_qual = st.slider(
    "Overall Quality",
    1,
    10,
    5
)

#no.of cars that can fit in the garage. More cars usually means:
#bigger garage
garage_cars = st.slider(
    "Garage Cars",
    0,
    5,
    2
)

#Basement space used for:storage,rooms,gym,home theater,laundry. Larger basement area can mean:
#more usable space
total_bsmt_sf = st.number_input(
    "Total Basement Area",
    min_value=0,
    max_value=3000,
    value=800
)

# PREDICT BUTTON

if st.button("Predict Price"):

    features = np.array([
        [
            gr_liv_area,
            overall_qual,
            garage_cars,
            total_bsmt_sf
        ]
    ])
    # SCALE FEATURES
    scaled_features = scaler.transform(features)
    # PREDICT
    prediction = model.predict(scaled_features)
    # DISPLAY RESULT
    st.success(
        f"Predicted House Price: ${prediction[0]:,.2f}"
    )