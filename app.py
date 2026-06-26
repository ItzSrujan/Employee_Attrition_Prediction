import streamlit as st
import pandas as pd
import pickle
import numpy as np

## Load the model
@st.cache_resource
def load_model():
    with open('./models/xgb_model.pkl','rb') as file:
        model = pickle.load(file)
    return model
model = load_model()
st.success("✅ Model loaded successfully!")

## Page configuration
st.set_page_config(
    page_title='Employee Attrition Prediction',
    layout='wide',
    initial_sidebar_state='expanded'
)

## Main title
st.title('Employee Attrition Prediction System')
st.markdown('''
            Predict whether an employee is likely to leave the company or not
''')
st.divider()
st.subheader('Employee Information')
st.info('The employee input form will appear here.')

## Form
with st.form('emp_form'):
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input(
            'Age',
            min_value=18,
            max_value=60,
            value=30
        )
        
        business_travel = st.selectbox(
            'Business Travel',
            [
                'Non-Travel',
                'Travel_Rarely',
                'Travel_Frequently'
            ]
        )
        
        department = st.selectbox(
            'Department',
            [
                'Sales',
                'Research & Development',
                'Human Resources'
            ]
        )
        
        distance_from_home = st.number_input(
            'Distance from home',
            min_value=1,
            max_value=29,
            value=10
        )
        
        education = st.selectbox(
            "Education",
            [1,2,3,4,5]
        )

        education_field = st.selectbox(
            "Education Field",
            [
                "Life Sciences",
                "Medical",
                "Marketing",
                "Technical Degree",
                "Human Resources",
                "Other"
            ]
        )

        gender = st.selectbox(
            "Gender",
            [
                "Male",
                "Female"
            ]
        )

        job_role = st.selectbox(
            "Job Role",
            [
                "Sales Executive",
                "Research Scientist",
                "Laboratory Technician",
                "Manufacturing Director",
                "Healthcare Representative",
                "Manager",
                "Sales Representative",
                "Research Director",
                "Human Resources"
            ]
        )

        marital_status = st.selectbox(
            "Marital Status",
            [
                "Single",
                "Married",
                "Divorced"
            ]
        )

        overtime = st.selectbox(
            "OverTime",
            [
                "No",
                "Yes"
            ]
        )

    with col2:

        daily_rate = st.number_input(
            "Daily Rate",
            min_value=100,
            max_value=1500,
            value=800
        )

        hourly_rate = st.number_input(
            "Hourly Rate",
            min_value=30,
            max_value=100,
            value=65
        )

        monthly_income = st.number_input(
            "Monthly Income",
            min_value=1000,
            max_value=20000,
            value=5000
        )

        monthly_rate = st.number_input(
            "Monthly Rate",
            min_value=2000,
            max_value=30000,
            value=15000
        )

        job_level = st.selectbox(
            "Job Level",
            [1,2,3,4,5]
        )

        job_involvement = st.selectbox(
            "Job Involvement",
            [1,2,3,4]
        )

        job_satisfaction = st.selectbox(
            "Job Satisfaction",
            [1,2,3,4]
        )

        environment_satisfaction = st.selectbox(
            "Environment Satisfaction",
            [1,2,3,4]
        )

        relationship_satisfaction = st.selectbox(
            "Relationship Satisfaction",
            [1,2,3,4]
        )

        work_life_balance = st.selectbox(
            "Work Life Balance",
            [1,2,3,4]
        )

        stock_option_level = st.selectbox(
            "Stock Option Level",
            [0,1,2,3]
        )

        num_companies_worked = st.number_input(
            "Number of Companies Worked",
            min_value=0,
            max_value=10,
            value=2
        )

        total_working_years = st.number_input(
            "Total Working Years",
            min_value=0,
            max_value=40,
            value=10
        )

        training_times_last_year = st.selectbox(
            "Training Times Last Year",
            [0,1,2,3,4,5,6]
        )

        percent_salary_hike = st.number_input(
            "Percent Salary Hike",
            min_value=11,
            max_value=25,
            value=15
        )

        performance_rating = st.selectbox(
            "Performance Rating",
            [3,4]
        )

        years_at_company = st.number_input(
            "Years At Company",
            min_value=0,
            max_value=40,
            value=5
        )

        years_in_current_role = st.number_input(
            "Years In Current Role",
            min_value=0,
            max_value=20,
            value=3
        )

        years_since_last_promotion = st.number_input(
            "Years Since Last Promotion",
            min_value=0,
            max_value=15,
            value=1
        )

        years_with_curr_manager = st.number_input(
            "Years With Current Manager",
            min_value=0,
            max_value=20,
            value=3
        )
    
        submitted = st.form_submit_button(
            "🔍 Predict Attrition"
        )

if submitted:
    employee_data = pd.DataFrame({
    "Age": [age],
    "BusinessTravel": [business_travel],
    "DailyRate": [daily_rate],
    "Department": [department],
    "DistanceFromHome": [distance_from_home],
    "Education": [education],
    "EducationField": [education_field],
    "EnvironmentSatisfaction": [environment_satisfaction],
    "Gender": [gender],
    "HourlyRate": [hourly_rate],
    "JobInvolvement": [job_involvement],
    "JobLevel": [job_level],
    "JobRole": [job_role],
    "JobSatisfaction": [job_satisfaction],
    "MaritalStatus": [marital_status],
    "MonthlyIncome": [monthly_income],
    "MonthlyRate": [monthly_rate],
    "NumCompaniesWorked": [num_companies_worked],
    "OverTime": [overtime],
    "PercentSalaryHike": [percent_salary_hike],
    "PerformanceRating": [performance_rating],
    "RelationshipSatisfaction": [relationship_satisfaction],
    "StockOptionLevel": [stock_option_level],
    "TotalWorkingYears": [total_working_years],
    "TrainingTimesLastYear": [training_times_last_year],
    "WorkLifeBalance": [work_life_balance],
    "YearsAtCompany": [years_at_company],
    "YearsInCurrentRole": [years_in_current_role],
    "YearsSinceLastPromotion": [years_since_last_promotion],
    "YearsWithCurrManager": [years_with_curr_manager]
})
    prediction = model.predict(employee_data)[0]

    prediction_probability = model.predict_proba(employee_data)[0]
    
    st.subheader("Prediction")

    if prediction == 1:
        st.write('Employee is likely to leave the company')
    else:
        st.write('Employee is likely to stay with the company')
        
    leave_probability = prediction_probability[1] * 100
    
    st.metric(
        label = 'Attrition Probablity',
        value=f'{leave_probability:.2f}%'
    )

    if leave_probability < 30:
        st.write('Risk Level : Low')
    
    elif leave_probability < 60:
        st.write('Risk Level : Medium')
    
    else:
        st.write('Risk Level : High')
    
    if leave_probability >= 60:

        st.warning("""
    Recommended HR Actions

    • Schedule a retention discussion

    • Review workload and overtime

    • Discuss career growth opportunities
    """)

    elif leave_probability >= 30:

        st.info("""
    Recommended HR Actions

    • Monitor employee satisfaction

    • Conduct regular feedback sessions
    """)

    else:

        st.success("""
    Recommended HR Actions

    • Continue regular engagement

    • Maintain current work environment
    """)