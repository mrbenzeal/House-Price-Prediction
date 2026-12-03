"""Importing The Python tools For My 'train' Script"""
import json 
from IPython.display import Image, display 
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import joblib 
from sklearn.datasets import fetch_california_housing 
from sklearn.model_selection import train_test_split 
from sklearn.impute import SimpleImputer 
from sklearn.pipeline import Pipeline 
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LinearRegression, Ridge 
from sklearn.metrics import mean_absolute_error, r2_score 
from pathlib import Path 

"""My Project Folders & File Paths"""
BASE = Path(__file__).resolve().parent 
DATA = BASE / "data" 
ART = BASE / "artifacts" 
ART.mkdir(parents=True, exist_ok=True) 
DATA.mkdir(parents=True, exist_ok=True) 

"""My Selected Data Features"""
FEATURES=["MedInc","HouseAge","AveRooms","AveBedrms","Population","AveOccup","Latitude","Longitude"] 

"""Defining My 'load_data' Function"""
def load_data(): 
    try: raw=fetch_california_housing(as_frame=True) 
    except Exception as exc: raise RuntimeError("California Housing requires a first-time internet download. Try again online.") from exc 
    x=raw.data[FEATURES].copy();y=raw.target.copy();return x,y 

"""Defining My 'main' Function"""
def main(): 
    x,y=load_data();print("Shape:",x.shape,"\nMissing:",x.isna().sum().to_dict());print("\nCorrelations:\n",x.assign(MedHouseVal=y).corr(numeric_only=True)["MedHouseVal"].sort_values(ascending=False)) 
    
    corr=x.assign(MedHouseVal=y).corr(numeric_only=True) 
    
    fig,ax=plt.subplots(figsize=(8,6));image=ax.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1);ax.set_xticks(range(len(corr)),corr.columns,rotation=60,ha="right");ax.set_yticks(range(len(corr)),corr.index);fig.colorbar(image,ax=ax);fig.tight_layout();fig.savefig(ART/"eda_correlations.png",dpi=140);plt.close(fig) 
    
    # Keep all eight documented source features for reproducibility and app parity. 
    
    xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=.2,random_state=42) 
    
    models={"linear_regression":LinearRegression(),"ridge":Ridge(alpha=10.0)} 
    
    reports={};fitted={} 
    for name,est in models.items(): 
        pipeline=Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler()),("regressor",est)]) 
        pipeline.fit(xtrain,ytrain);prediction=pipeline.predict(xtest) 
        reports[name]={"mae_100k_usd":float(mean_absolute_error(ytest,prediction)),"r2":float(r2_score(ytest,prediction))} 
        fitted[name]=pipeline 
    
    best=min(reports,key=lambda k:reports[k]["mae_100k_usd"]) 
    
    joblib.dump(fitted[best],ART/"model.joblib") 
    
    prediction=fitted[best].predict(xtest) 
    
    fig,ax=plt.subplots(figsize=(6,5));ax.scatter(ytest,prediction,s=6,alpha=.25);ax.plot([0,5],[0,5],"k--");ax.set(xlabel="Actual ($100k units)",ylabel="Predicted ($100k units)",title="Held-out actual vs predicted");fig.tight_layout();fig.savefig(ART/"actual_vs_predicted.png",dpi=140);plt.close(fig) 
    
    report={"dataset_rows":len(x),"features":FEATURES,"selected_model":best,"evaluation":reports,"split":"80/20 holdout, random_state=42","target_units":"$100,000 units; multiplied by 100000 for app display","limitations":"California block-group median house value, not individual house sale prices; historical dataset; target top-coded near $500,000."} 
    
    (ART/"metrics.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2)) 

"""Condition For The Main Entry Point Of My Script"""
if __name__=="__main__": 
    main() 
