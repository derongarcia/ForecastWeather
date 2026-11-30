# ForecastWeather

# Weather Pattern Forecasting with RNN — Warsaw

## 1. Introduction
This project applies deep learning to weather forecasting by building a Recurrent Neural Network (RNN) that predicts the daily average temperature in Warsaw from its historical record; because temperature is sequential data whose value at any given day depends on the days before it and follows a yearly seasonal cycle, it serves as a clear demonstration of how an RNN uses its internal memory (hidden state) to learn temporal dependencies that a conventional Feedforward Neural Network cannot capture.

## 2. Case Description
The problem is framed as a time-series regression task in which the model reads a sliding window of the most recent days (e.g. 30 days) of temperature and predicts the temperature of the following day; this framing suits an RNN well because weather is driven by short-term momentum and long-term seasonality, and it conveniently requires no manual labeling since the target (the next day's temperature) is derived automatically from the sequence itself, making it a self-supervised forecasting problem with real-world value for energy planning, agriculture, and daily activities.

## 3. Data Description
The dataset holds daily weather observations from the OKECIE station in Warsaw, Poland beginning on 1 January 1993, where each row is one calendar day indexed by the `DATE` column and the measured variables are `PRCP` (precipitation), `SNWD` (snow depth), `TAVG` (average temperature), `TMAX` (maximum temperature), and `TMIN` (minimum temperature); `TAVG` is selected as the forecasting target because it is the most complete and representative column, while the others contain a substantial number of missing values that must be handled during preprocessing.

## 4. Performance Analysis
Model quality is evaluated on an unseen, chronologically held-out test set (the final 20% of the timeline so no future data leaks into training) using RMSE and MAE in degrees Celsius together with the R² score, and—most importantly—it is benchmarked against a naive "tomorrow = today" persistence baseline, because only by beating that baseline and achieving a positive R² can we prove that the RNN has genuinely learned the underlying temporal pattern rather than merely echoing the previous value or guessing the mean.

## 5. Coding
The implementation in `weather_rnn_forecast.ipynb` proceeds through a full pipeline: it loads the CSV and sorts it chronologically, fills missing values with time-based interpolation followed by forward/backward fill, normalizes the series with `MinMaxScaler` (fitted only on the training split to avoid leakage), reshapes the data into sliding-window sequences of shape `(samples, timesteps, features)`, builds and trains a stacked `SimpleRNN` model with dropout regularization and early stopping under an MSE loss, and finally evaluates the result by plotting predicted versus actual temperatures and producing a multi-step autoregressive forecast for the coming days.
