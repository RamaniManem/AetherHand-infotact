

\# AetherHound - Three Module Integration



\## Project Overview



AetherHound is a software-based RF and Acoustic covert-channel

detection prototype using simulated signal data.



\## Module 1 - Signal Processing



\- Generates synthetic RF and Acoustic signals.

\- Supports normal and artificially injected anomaly signals.

\- Produces signal samples for machine learning analysis.



\## Module 2 - Machine Learning Detection



\- Extracts 100 FFT features from each signal.

\- Uses separate RF and Acoustic Autoencoder models.

\- Applies saved preprocessing scalers and calibrated thresholds.

\- Produces anomaly scores and predictions.



\## Module 3 - Dashboard and Alert Management



\- Receives predictions from Module 2.

\- Classifies detection results into alert statuses.

\- Stores alert records in logs/alerts.json.

\- Supports dashboard visualization and alert history.



\## Integrated Workflow



Module 1 -> Module 2 -> Module 3



1\. Generate a synthetic signal.

2\. Extract signal features.

3\. Load the corresponding trained model.

4\. Calculate the reconstruction error.

5\. Classify the signal.

6\. Create and store an alert.



\## Model Training



Training script:



module2\_ml/training/train\_module1\_models.py



Saved models:



\- module2\_ml/saved\_models/RF/

\- module2\_ml/saved\_models/Acoustic/



\## Project Limitations



\- Uses simulated signals rather than real RF or acoustic hardware.

\- Detection performance depends on the synthetic training dataset.

\- Further testing is required before real-world deployment.



