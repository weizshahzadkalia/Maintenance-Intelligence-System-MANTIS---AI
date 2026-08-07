# 🤖 MANTIS-AI

### Maintenance Intelligence System powered by Artificial Intelligence

MANTIS-AI is an AI-powered predictive maintenance prototype developed as a portfolio project demonstrating the application of Machine Learning, Reliability Engineering, and Large Language Models (LLMs) in industrial maintenance.

The project simulates how a manufacturing company can transform paper-based maintenance records into an intelligent maintenance decision support system.

---

## 🎯 Project Objective

Manufacturing companies often possess years of maintenance history, but most of the information remains underutilized because it exists as handwritten reports, Excel files, or isolated databases.

MANTIS-AI aims to convert those historical records into actionable insights by combining:

- OCR-based maintenance report digitization
- Maintenance data analytics
- Reliability engineering
- Probabilistic downtime prediction
- AI-powered maintenance assistant

---

## 🚀 Features

### 📄 OCR Digitization

Convert scanned maintenance reports into structured maintenance records.

- Optical Character Recognition (OCR)
- Automatic field extraction
- Historical maintenance database generation

---

### 📊 Maintenance Dashboard

Interactive maintenance KPIs including:

- Downtime Trend
- Machine Performance
- Failure Frequency
- Top Failure Categories
- Maintenance History

---

### 🏭 Machine Information

Detailed machine profiles including:

- Machine specification
- Historical failures
- Failure distribution
- MTBF
- MTTR
- Reliability metrics

---

### 📈 Downtime Prediction

Predict future machine downtime using probabilistic models.

Current implementation:

- Monte Carlo Simulation
- Exponential Distribution
- Lognormal Distribution

Outputs include:

- Expected downtime
- Confidence interval
- Failure probability

---

### 🤖 AI Maintenance Assistant

An LLM-powered chatbot capable of answering questions such as:

- What is the maintenance history of Machine 3?
- Which machine has the highest downtime?
- What failures occur most frequently?
- What is the predicted downtime next week?
- Explain the reliability trend of Machine 5.
- Recommend preventive maintenance actions.

The assistant retrieves information directly from structured maintenance records instead of generating unsupported answers.

---

## 🧠 AI & Data Science Components

### Machine Learning

- Predictive Analytics
- Feature Engineering
- Statistical Modeling

### Reliability Engineering

- MTBF
- MTTR
- Failure Distribution
- Reliability Analysis

### Simulation

- Monte Carlo Simulation
- Probability Distribution Fitting

### Natural Language AI

- Retrieval-Augmented Generation (RAG)
- LLM-based Question Answering
- Context-aware Maintenance Assistant

---

## 🏗 System Workflow

```text
Maintenance Report
        │
        ▼
      OCR
        │
        ▼
Data Cleaning
        │
        ▼
Maintenance Database
        │
        ├──────────────► Dashboard
        │
        ├──────────────► Reliability Analysis
        │
        ├──────────────► Downtime Prediction
        │
        └──────────────► AI Assistant
```

---

## 🛠 Technology Stack

### Frontend

- Streamlit

### Backend

- Python

### Data Processing

- Pandas
- NumPy

### Machine Learning

- Scikit-Learn
- XGBoost

### Statistics

- SciPy

### Visualization

- Plotly
- Matplotlib

### AI

- Groq API
- Large Language Model (LLM)

---

# 🚀 Getting Started

## 1. Clone the Repository

```bash
git clone https://github.com/weizshahzadkalia/Maintenance-Intelligence-System-MANTIS---AI.git
```

Navigate to the project directory:

```bash
cd Maintenance-Intelligence-System-MANTIS---AI
```

---

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Required Packages

```bash
pip install -r requirements.txt
```

---

## 4. Configure the API Key

Create the following file:

```text
.streamlit/secrets.toml
```

Add your Groq API key:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

You can obtain a free API key at:

https://console.groq.com/

---

## 5. Run the Application

```bash
streamlit run app.py
```

After a few seconds, Streamlit will automatically open your browser.

If it does not open automatically, visit:

```
http://localhost:8501
```

---

## 💡 How to Use

Once the application is running, you can:

1. Explore maintenance KPIs from the **Dashboard**.
2. View historical machine information and maintenance records.
3. Predict future machine downtime using Monte Carlo simulation.
4. Ask questions using the **AI Maintenance Assistant**.

Example questions:

```
Which machine has the highest downtime?

Show the maintenance history of Machine 3.

Predict downtime for Machine 5.

Explain why Machine 4 has poor reliability.

Recommend preventive maintenance.
```

---

## 📁 Project Structure

```text
MANTIS-AI/
│
├── app.py
├── data/
│
├── models/
│   ├── downtime_distribution.pkl
│   └── ...
│
├── src/
│   ├── retrieval.py
│   ├── chatbot.py
│   ├── availability.py
│   ├── reliability.py
│   ├── feature_engineering.py
│   └── ...
│
├── notebooks/
│
├── tests/
│
├── assets/
│
├── requirements.txt
│
└── README.md
```

---

## 📊 Example Dashboard

The dashboard provides maintenance KPIs such as:

- Total Downtime
- Number of Failures
- Failure Categories
- Machine Ranking
- Maintenance Trend
- Reliability Metrics

> **Dashboard screenshots will be added here.**

---

## 💬 Example Questions

The AI assistant supports natural language questions such as:

```text
What is the maintenance history of Machine 2?

Which machine has the highest downtime?

Predict downtime for Machine 5 next week.

Show failures related to hydraulic systems.

Explain why Machine 4 has poor reliability.

Recommend preventive maintenance.
```

---

## 📈 Future Development

Planned enhancements include:

- Computer Vision for fault detection
- Predictive Remaining Useful Life (RUL)
- Failure root cause analysis
- Automatic work order generation
- SAP PM integration
- IoT sensor integration
- Time-series forecasting
- Multi-factory deployment

---

## 📚 Learning Objectives

This project demonstrates practical applications of:

- Industrial Engineering
- Maintenance Engineering
- Reliability Engineering
- Data Analytics
- Machine Learning
- Artificial Intelligence
- Manufacturing Intelligence

---

## 👨‍💻 Author

**Weiz Shahzad Kalia**

Industrial Engineering Manager

Focused on applying Artificial Intelligence and Data Science to manufacturing systems, Lean Manufacturing, Operational Excellence, and Decision Support Systems.

**LinkedIn**

https://www.linkedin.com/in/weizshahzadkalia/

---

## 📄 License

This project is intended for educational and portfolio purposes.

> **Disclaimer:** This project is a portfolio prototype demonstrating the application of Artificial Intelligence, Machine Learning, Reliability Engineering, and Large Language Models in industrial maintenance. Any maintenance data included has been anonymized or synthesized for demonstration purposes.