"""Importing The Python tools For My 'streamlit_app' Script"""
import streamlit as st 
import pandas as pd 
import joblib 
from pathlib import Path 

#Loading Of The Trained Model & The Full Backend Of The streamlit_app
st.set_page_config(page_title="California Housing",page_icon="🏡") 
st.title("🏡 California housing value estimate") 
st.caption("Tech4Youth capstone • Obinna Ani (@mrbenzeal)") 
@st.cache_resource 

def model(): return joblib.load(Path(__file__).parent/"artifacts/model.joblib") 

with st.form("housing"): 
    a,b=st.columns(2) 
    with a: 
        income=st.number_input("Median income (dataset units: $10k)",min_value=0.0,value=3.87,step=.1) 
        age=st.number_input("Median house age (years)",min_value=0.0,value=29.0) 
        rooms=st.number_input("Average rooms per household",min_value=0.0,value=5.4) 
        bedrooms=st.number_input("Average bedrooms per household",min_value=0.0,value=1.1) 
    with b: # Create the second column for input fields
        population=st.number_input("Block population",min_value=0.0,value=1400.0) 
        occupancy=st.number_input("Average household occupancy",min_value=0.1,value=3.0) 
        lat=st.number_input("Latitude",min_value=32.0,max_value=42.0,value=36.8) 
        lon=st.number_input("Longitude",min_value=-125.0,max_value=-114.0,value=-119.6) 
    submitted=st.form_submit_button("Estimate housing value") 

if submitted: 
    sample=pd.DataFrame([dict(MedInc=income,HouseAge=age,AveRooms=rooms,AveBedrms=bedrooms,Population=population,AveOccup=occupancy,Latitude=lat,Longitude=lon)]) 
    dollars=float(model().predict(sample)[0])*100000 
    st.metric("Estimated median block-group house value",f"${dollars:,.0f}") 
    st.info("This is an estimate of a historical census block-group median, not an appraisal of an individual house.") 
