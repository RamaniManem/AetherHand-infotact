# 🛡️ AetherHound – Air-Gapped RF & Acoustic Covert Channel Detector

AetherHound is a software-based security monitoring prototype designed to demonstrate the identification of potentially abnormal patterns in simulated Radio Frequency (RF) and acoustic signals.

The project combines signal processing, machine learning, and an interactive monitoring dashboard to demonstrate a possible approach to detecting covert communication patterns in air-gapped environments.

> **Note:** This prototype currently uses synthetic and simulated data for demonstration. It does not perform real-time RF or acoustic detection.

---

## 🎯 Project Objectives

- Simulate RF and acoustic signal patterns.
- Explore anomaly detection using machine learning.
- Visualize signal behavior through an interactive dashboard.
- Generate and classify security alerts.
- Maintain alert history and support data export.
- Integrate signal processing, ML detection, and dashboard modules.

## 🧩 Project Modules

| Module | Responsibility | Status |
|---|---|---|
| Module 1 | Signal Processing | In development |
| Module 2 | Machine Learning & Anomaly Detection | In development |
| Module 3 | Dashboard, Alerts & Integration | Standalone prototype functional |

## 🚀 Module 3 – Dashboard, Alerts & Integration

Module 3 focuses on developing an interactive security monitoring dashboard using Python and Streamlit.

### Implemented Features

- **Interactive Dashboard:** Dark-themed monitoring interface built using Streamlit.
- **RF Signal Visualization:** Displays simulated RF waveform patterns.
- **Acoustic Signal Visualization:** Displays simulated acoustic waveform patterns.
- **Synthetic Event Generation:** Generates sample events for demonstration.
- **Anomaly Classification:** Classifies synthetic anomaly scores into Normal, Warning, and Critical levels.
- **Alert Management:** Generates and maintains alert records.
- **Persistent Alert History:** Stores alert records in JSON format.
- **Filtering:** Filters events based on signal type and severity.
- **Data Export:** Supports downloading filtered alert records in JSON and CSV formats.
- **Visualization:** Uses Plotly for interactive signal charts.

### Alert Classification

| Anomaly Score | Classification |
|---|---|
| Below 0.50 | Normal |
| 0.50 – 0.79 | Warning |
| 0.80 and above | Critical |

These thresholds are currently used for the synthetic dashboard demonstration. They are not the calibrated thresholds of the Module 2 ML model.

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- JSON
- Git and GitHub
- PyTorch and Scikit-learn (Module 2)

## 📁 Project Structure

```text
AetherHand-infotact/
│
├── dashboard/
│   ├── app.py
│   ├── alerts.py
│   └── visualization.py
│
├── data/
│
├── logs/
│   └── alerts.json
│
├── module2_ml/
│   ├── datasets/
│   ├── detection/
│   ├── evaluation/
│   ├── models/
│   ├── preprocessing/
│   ├── tests/
│   └── training/
│
├── signal_processing/
│
├── simulation/
│   └── generate_dataset.py
│
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/RamaniManem/AetherHand-infotact.git
```

### 2. Navigate to the Project Folder

```bash
cd AetherHand-infotact
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dashboard Dependencies

```bash
pip install streamlit numpy pandas plotly
```

### 6. Run the Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your default browser.

## 📊 Dashboard Workflow

1. Generate synthetic RF and acoustic events.
2. Visualize the simulated signal patterns.
3. Calculate demonstration anomaly scores.
4. Classify events into Normal, Warning, and Critical categories.
5. View alert summaries and historical records.
6. Filter alerts by signal type and severity.
7. Export filtered alert data in JSON or CSV format.

## 📅 Development Progress

### Week 1 – Project Setup and Planning
- Studied project requirements and architecture.
- Planned Module 3 responsibilities.
- Established the repository and development environment.
- Identified dashboard requirements and core functionalities.

### Week 2 – Dashboard Development
- Developed the Streamlit monitoring dashboard.
- Implemented simulated RF and acoustic visualizations.
- Added synthetic event generation.
- Implemented anomaly classification and alert management.
- Developed persistent JSON alert logging.

### Week 3 – Testing and Improvements
- Tested dashboard functionality using synthetic data.
- Implemented signal-type and severity filters.
- Improved anomaly score display.
- Verified alert history and persistent storage.
- Implemented and tested JSON and CSV exports.
- Reviewed Module 2 inference requirements for future integration.

## 🔗 Future Enhancements

- Integrate Module 1 signal-processing outputs.
- Connect Module 2 trained ML model predictions.
- Establish a common input and output format across modules.
- Implement complete end-to-end testing.
- Improve detection reporting and monitoring capabilities.

## 👥 Team

**Project:** AetherHound  
**Domain:** Cybersecurity | Signal Processing | Machine Learning

**Module 3 Lead:** Ramani Manem

## 📌 Project Status

The standalone Module 3 dashboard is functional with synthetic data. Integration with the signal-processing and machine-learning modules is pending.

---

<<<<<<< HEAD
*Developed as part of the Infotact internship project.*
=======
*Developed as part of the Infotact internship project.*
>>>>>>> origin/Nikhil-M3
