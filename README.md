---

# Solar Energy Forecasting and PV System Modelling

## Project Overview
This project focuses on forecasting solar radiation in Ibadan, Oyo State, Nigeria, and modeling energy generation using photovoltaic (PV) systems. The methodology involves predicting **clear sky radiations** using weather variables only, followed by predicting **cloudy sky radiation** based on the predicted clear sky radiations, weather variables and `Cloud Type`. The study is conducted for **annual forecasting**, as well as separate analyses for the **wet season** and **dry season**.

Finally, the predicted solar radiation is used to model the **actual energy output** of a PV system, incorporating solar panel characteristics and inverter parameters to estimate energy production.

This research was conducted as part of my MSc Energy Economics dissertation at the **Centre for Petroleum, Energy Economics, and Law (CPEEL), University of Ibadan**.

## Methodology
### 1. Predicting Clear Sky Radiation
- Utilized weather variables (temperature, humidity, wind speed, etc.).
- Applied **Machine Learning models** to estimate clear sky solar radiation components.

### 2. Predicting Cloudy Sky Radiation
- Used **predicted clear sky radiation components** alongside weather variables and cloud type.
- Developed separate models for **annual, wet season, and dry season** forecasts.

### 3. Model Selection and Validation
- The **Random Forest model** was the best-performing model.
- Used the **Random Forest model** to make predictions on the **validation dataset (year 2022)**.
- The original dataset spans from **2005 to 2022**, with training and test data from **2005 to 2021**.
- Performance metrics were computed on the test set, while model predictions were made using the 2022 validation set. The predicted values for 2022 were plotted against the actual values to assess how well the model performed on unseen data.
- The validated predictions were then used as input for **PVLIB** to model energy generation.

### 4. PV System Energy Modeling
- Converted predicted solar radiation into **actual energy output**.
- Integrated **solar panel specifications** and **inverter efficiency parameters** using PV modeling libraries.

## Findings
- **Random Forest** consistently outperformed CNN and LSTM models across all scenarios.
- Model performance improved significantly during the **dry season**, showing lower errors compared to the wet season.
- For the **annual model**, Random Forest achieved:
  - DHI nRMSE: **0.22**
  - DNI nRMSE: **0.33**
  - GHI nRMSE: **0.19**
- In the **wet season**, performance dropped slightly due to higher cloud variability:
  - DHI nRMSE: **0.27**
  - DNI nRMSE: **0.50**
  - GHI nRMSE: **0.27**
- The **dry season** results showed the highest accuracy:
  - DHI nRMSE: **0.15**
  - DNI nRMSE: **0.22**
  - GHI nRMSE: **0.12**
- These findings highlight the value of developing separate seasonal models and reinforce the effectiveness of Random Forest for solar radiation forecasting.
## Data Source
- **Dataset:** Retrieved from the **[National Solar Radiation Database (NSRDB)](https://nsrdb.nrel.gov/data-viewer)** of **NREL (National Renewable Energy Laboratory).**

## Technologies Used
- **Python** (pandas, NumPy, scikit-learn, TensorFlow, PVLIB)
- **Machine Learning** (Random Forest, LSTM, CNN)
- **Data Visualization** (Matplotlib, Seaborn)
- **Solar Energy Simulation** (PVLIB)

## Repository Structure
```
/solar-energy-forecasting
│── datasets/            # Raw and processed datasets
│── notebooks/           # Jupyter notebooks for analysis and modeling
│── models/              # Trained models + scalers (gitignored — see docs/MODELS.md)
│── docs/                # Additional documentation
│── LICENSE            
│── README.md           
```

The trained model artifacts in `models/` follow a structured naming convention
(`{stage}_{scenario}_{model}`) and each ships with its feature/target scalers. See
[docs/MODELS.md](./docs/MODELS.md) for a full explanation of the files and how to load a
model to make a prediction.

## How to Use
1. Clone this repository:
   ```sh
   git clone https://github.com/peterobarotu/Solar_Energy_Forecasting.git
   ```
2. Run the Jupyter notebooks in the `/notebooks/` directory to reproduce results.
   
---

## License  
This project is licensed under the **Creative Commons Attribution 4.0 International (CC BY 4.0) License**. You are free to share and adapt the material as long as proper credit is given.  

For full details, see the [LICENSE.txt](./LICENSE.txt) file. 

---

## Author  
**Obarotu Peter Urhuerhi**  
MSc Energy Economics, CPEEL, University of Ibadan  
LinkedIn:  http://www.linkedin.com/in/obarotu-urhuerhi-0b8899225  
GitHub: https://github.com/peterobarotu/

---
