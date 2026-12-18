# employee-attrition-prediction
Machine Learning–Based Employee Attrition Prediction and Risk Scoring System
Detailed guide and project requirements for the Machine Learning–Based Employee Attrition Prediction and Risk Scoring System analysis.

Background and Context:
However, HR leaders still lack the ability to answer:
Which specific employees are most likely to leave in the near future?
This project introduces predictive intelligence that enables:

• Early identification of high-risk employees
• Targeted retention interventions
• Data-driven workforce planning
Unified Mentor
Palo Alto Networks
Problem Statement
• Palo Alto Networks faces challenges such as:
- ● Sudden, unanticipated resignations
- ● Loss of high-performing or critical employees
- ● Reactive counter-offers that come too late
• The organization lacks:
- ● A systematic way to predict attrition risk
- ● Quantitative risk scores for employees
- ● Visibility into key drivers influencing exit decisions.
Dataset Fields Description:
Field Name	Description
Age	Age of the employee in years
Attrition	Indicates whether the employee left the organization (0 / 1)
BusinessTravel	Frequency of business travel (Non-Travel, Travel Rarely, Travel Frequently)
DailyRate	Daily compensation rate of the employee
Department	Department where the employee works (e.g., R&D, Sales, HR)
DistanceFromHome	Distance between employee’s home and workplace
Education	Education level (1:Below College, 2:College, 3:Bachelor, 4:Master, 5:Doctor)
EducationField	Field of education (e.g., Life Sciences, Medical, Technical)
EnvironmentSatisfaction	Satisfaction with the work environment (1 = Low, 4 = High)
Gender	Gender of the employee (Male / Female)
HourlyRate	Hourly wage of the employee
JobInvolvement	Level of involvement in work (1 = Low, 4 = High)
JobLevel	Job seniority level (1 = Entry level, higher values = senior roles)
JobRole	Specific job role or designation of the employee
JobSatisfaction	Satisfaction with the job role (1 = Low, 4 = High)
MaritalStatus	Marital status of the employee (Single, Married, Divorced)
MonthlyIncome	Monthly salary earned by the employee
MonthlyRate	Monthly compensation rate (administrative pay metric)
NumCompaniesWorked	Number of companies the employee has worked for previously
OverTime	Indicates whether the employee works overtime (Yes / No)
PercentSalaryHike	Percentage increase in salary during the last appraisal
PerformanceRating	Performance evaluation score of the employee
RelationshipSatisfaction	Satisfaction with workplace relationships (1 = Low, 4 = High)
StockOptionLevel	Level of stock options granted to the employee
TotalWorkingYears	Total professional experience across all companies (in years)
TrainingTimesLastYear	Number of training programs attended in the last year
WorkLifeBalance	Work-life balance rating (1 = Poor, 4 = Excellent)
YearsAtCompany	Number of years the employee has worked at Palo Alto Networks
YearsInCurrentRole	Number of years in the current role
YearsSinceLastPromotion	Number of years since the last promotion
YearsWithCurrManager	Number of years working with the current manager
Data Science Methodology (Step-by-Step)

Data Preprocessing
• Encode categorical variables (Label / One-Hot Encoding)
• Scale numerical features
• Handle class imbalance (SMOTE or class weights)
• Train–test split with stratification
Feature Engineering
• Income-to-experience ratio
• Promotion delay indicators
• Engagement composite score
• Workload stress flag

Model Development
• Baseline Models
● Logistic Regression (interpretability baseline)
• Advanced Models
● Random Forest Classifier
● Gradient Boosting / XGBoost
Model Evaluation
Metric	Purpose
Accuracy	Overall correctness
Precision	False-positive control
Recall	Attrition detection capability
F1-Score	Balance between precision & recall
ROC–AUC	Overall classification power
Risk Scoring Framework
Each employee is assigned:

• Attrition Probability (0–1)
• Risk Category:
○ Low Risk (<30%)
○ Medium Risk (30–60%)
○ High Risk (>60%)
Model Explainability
To ensure HR trust:

• Feature importance analysis
• SHAP value explanations (optional)
• Individual-level reason codes (e.g., low satisfaction + high overtime)
Streamlit Web Application Requirements

Dashboard Modules
• Attrition Risk Dashboard
● Overall risk distribution
● High-risk employee counts
• Employee Risk Profile
● Individual attrition probability
● Key contributing factors
• Department-Level Risk View
● Aggregated risk by department & role
• Explainability Panel
● Feature importance
● What-if scenario exploration

User Capabilities
• Department & role filters
• Risk threshold sliders
• Employee ID selector
Deliverables and Submission
• Research paper (EDA, insights, recommendations)
• Streamlit dashboard (live analytics)
• Executive summary for government stakeholders
Conclusion
This project transforms HR analytics at Palo Alto Networks from descriptive and diagnostic insights into predictive decision intelligence. By forecasting employee attrition risk and providing explainable insights, the organization can move from reactive retention efforts to proactive, employee-centric workforce management

Author-
P.Rahul
