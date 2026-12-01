"""Importing The Python tools For My 'streamlit_app' Script"""
import streamlit as st # Streamlit is an open-source Python library that allows you to create interactive web applications for data science and machine learning projects with minimal effort. It provides a simple way to build user interfaces and visualize data.
import pandas as pd # Pandas is a popular Python library for data manipulation and analysis. It provides data structures like DataFrames that make it easy to work with structured data.
import joblib # Joblib is a library for efficiently serializing and deserializing Python objects, often used for saving and loading machine learning models.
from pathlib import Path # The pathlib module provides an object-oriented interface for working with file system paths. It allows you to manipulate and interact with file paths in a more intuitive way compared to traditional string-based methods.

"""Loading Of The Trained Model & The Full Backend Of The 'streamlit_app' """
st.set_page_config(page_title="California Housing",page_icon="🏡") # Set the page configuration for the Streamlit app
st.title("🏡 California housing value estimate") # Set the title of the Streamlit app
st.caption("Tech4Youth capstone • Obinna Ani (@mrbenzeal)") # Set a caption for the Streamlit app
@st.cache_resource # Cache the model loading function to improve performance by avoiding reloading the model on every interaction

def model(): return joblib.load(Path(__file__).parent/"artifacts/model.joblib") # Load the machine learning model from a joblib file located in the "artifacts" directory relative to the current script's location

with st.form("housing"): # Create a form in the Streamlit app for user input
    a,b=st.columns(2) # Create two columns in the Streamlit app layout to organize the input fields for user interaction
    with a: # Create the first column for input fields
        income=st.number_input("Median income (dataset units: $10k)",min_value=0.0,value=3.87,step=.1) # Create a number input field for the user's median income in dataset units (where 1 unit = $10,000), with a minimum value of 0.0, a default value of 3.87, and a step size of 0.1
        age=st.number_input("Median house age (years)",min_value=0.0,value=29.0) # Create a number input field for the user's median house age in years, with a minimum value of 0.0 and a default value of 29.0
        rooms=st.number_input("Average rooms per household",min_value=0.0,value=5.4) # Create a number input field for the user's average number of rooms per household, with a minimum value of 0.0 and a default value of 5.4
        bedrooms=st.number_input("Average bedrooms per household",min_value=0.0,value=1.1) # Create a number input field for the user's average number of bedrooms per household, with a minimum value of 0.0 and a default value of 1.1
    with b: # Create the second column for input fields
        population=st.number_input("Block population",min_value=0.0,value=1400.0) # Create a number input field for the user's block population, with a minimum value of 0.0 and a default value of 1400.0
        occupancy=st.number_input("Average household occupancy",min_value=0.1,value=3.0) # Create a number input field for the user's average household occupancy, with a minimum value of 0.1 and a default value of 3.0
        lat=st.number_input("Latitude",min_value=32.0,max_value=42.0,value=36.8) # Create a number input field for the user's latitude, with a minimum value of 32.0, a maximum value of 42.0, and a default value of 36.8
        lon=st.number_input("Longitude",min_value=-125.0,max_value=-114.0,value=-119.6) # Create a number input field for the user's longitude, with a minimum value of -125.0, a maximum value of -114.0, and a default value of -119.6
    submitted=st.form_submit_button("Estimate housing value") # Create a submit button for the form that triggers the housing value estimation when clicked

if submitted: # If the form is submitted, execute the following code block
    sample=pd.DataFrame([dict(MedInc=income,HouseAge=age,AveRooms=rooms,AveBedrms=bedrooms,Population=population,AveOccup=occupancy,Latitude=lat,Longitude=lon)]) # Create a DataFrame with the user's input values for median income, house age, average rooms, average bedrooms, block population, average household occupancy, latitude, and longitude
    dollars=float(model().predict(sample)[0])*100000 # Predict the median block-group house value using the loaded model and convert the result from dataset units to dollars by multiplying by 100,000
    st.metric("Estimated median block-group house value",f"${dollars:,.0f}") # Display the estimated median block-group house value in the Streamlit app
    st.info("This is an estimate of a historical census block-group median, not an appraisal of an individual house.") # Display an informational message indicating that the estimate is based on historical census block-group data and is not an appraisal of an individual house.
