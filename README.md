# California House Price Prediction Using Regression

![Python](https://img.shields.io/badge/Python-ML-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-App-red) ![License](https://img.shields.io/badge/License-MIT-green)

**Author:** Obinna Ani · [@mrbenzeal](https://github.com/mrbenzeal)  
**Programme:** Tech4Youth AI & Machine Learning — TechQuest STEM Academy  
**Category:** Regression

[Application demo](https://house-price-prediction-by-mrbenzeal.streamlit.app) · [Training code](https://github.com/mrbenzeal/House-Price-Prediction/blob/main/train.py) · [Evaluation evidence](https://github.com/mrbenzeal/House-Price-Prediction/blob/main/artifacts/metrics.json)

## Project overview

A regression application estimating historical California census block-group median house values using eight numerical inputs.

## Business problem

Estimating housing values consistently is difficult when demographic and geographic variables interact. A transparent baseline can support exploratory housing analytics.

## Objectives

- Explore housing characteristics.
- Compare regression baselines.
- Measure mae and r².
- Present estimates through a user-friendly application..

## Dataset and features

- Source: [California Housing (scikit-learn)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)
- Records used: 20,640
- Inputs: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude and Longitude.
- Target: median house value in $100,000 units.

## Technology stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Joblib, Jupyter Notebook, Streamlit and GitHub.

## Methodology

Explore feature correlations, split data 80/20 with seed 42, and fit pipelines containing median imputation, standardization and regression. Compare ordinary least squares with Ridge (alpha=10).

The training script generates reusable model artifacts and evaluation evidence. The Streamlit interface loads the saved model for interactive inference.

## Model comparison and results

| Model | MAE (USD) | R² |
| --- | --- | --- |
| Linear Regression | $53,320 | 0.5758 |
| Ridge Regression | $53,314 | 0.5761 |

**Selected model:** Ridge Regression.

Ridge achieves a marginally lower mean absolute error and higher R². The average absolute error is about $53,314, and R² indicates roughly 57.6% of held-out target variance is explained.

Results are from the repository's [saved evaluation report](artifacts/metrics.json). For supervised models, the holdout was also used to compare candidates; an independent final test or cross-validation would provide stronger evidence.

## Visualization

![Project analysis](artifacts/eda_correlations.png)

## Application demonstration

[Open Streamlit application](https://house-price-prediction-by-mrbenzeal.streamlit.app). Enter the eight housing and geographic features to obtain an estimated block-group median value in USD.

The URL is listed in the original repository; I checked public access before sharing.

## Repository structure

```text
House-Price-Prediction/
├── analysis.ipynb       # Exploratory analysis and workflow
├── train.py             # Preprocessing, model fitting and evaluation
├── streamlit_app.py     # Interactive application
├── requirements.txt    # Python dependencies
├── artifacts/          # Saved model, metrics and figures
├── README.md           # Project documentation
└── LICENSE             # MIT license
```

## Run locally

```bash
git clone https://github.com/mrbenzeal/House-Price-Prediction.git
cd House-Price-Prediction
python -m venv .venv
```

Activate the environment (Windows PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux use `source .venv/bin/activate`. Then:

```bash
python -m pip install -r requirements.txt
python train.py
py -m streamlit run streamlit_app.py
```

Open `analysis.ipynb` in Jupyter to explore the workflow. If dataset retrieval fails, consult the dataset source and training script for the expected file location. Only load trusted Joblib artifacts.

## Deployment

In Streamlit Community Cloud, select this repository, the `main` branch and `streamlit_app.py`. Ensure dependencies and generated model artifacts are present. Verify public permissions and test a sample input.

## Limitations and responsible use

Historical data, a target capped near $500,000, and aggregation at block-group level limit use for current individual property appraisal.

## Future improvements

Compare nonlinear regressors, use spatial validation and newer housing data, and quantify uncertainty.

##  :movie_camera: Video Demo
- After a brief introduction, let's dive a little deeper into the project.
- Here is the walkthrough of the California House Price project.

https://github.com/user-attachments/assets/d02d9e81-b6a9-4fd5-886d-2e2d743772bc

<p align="center">Video Demonstration</p>

## Author and license

I am **Obinna Ani**, an aspiring AI/ML practitioner seeking internship opportunities to apply and strengthen my skills in data analysis, model development and practical AI solutions.

GitHub: [mrbenzeal](https://github.com/mrbenzeal). 
Code is licensed under the [MIT License](LICENSE); dataset terms are separate.
