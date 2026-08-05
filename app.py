import streamlit as st
import pandas as pd
import joblib

# Load the model and preprocessing objects
model = joblib.load('logistic_regression_model.pkl')
le_department = joblib.load('le_department.pkl')
le_subject = joblib.load('le_subject.pkl')
le_target = joblib.load('le_target.pkl')
scaler = joblib.load('scaler.pkl')

st.title('Faculty Performance Prediction')
st.write('Enter faculty details to predict their performance rating.')

# Input fields for faculty data
department = st.selectbox('Department', le_department.classes_)
subject = st.selectbox('Subject', le_subject.classes_)
experience_years = st.slider('Experience Years', 0, 30, 5)
student_feedback = st.slider('Student Feedback (1-10)', 1, 3, 10)
pass_percentage = st.slider('Pass Percentage', 0, 100, 75)
average_marks = st.slider('Average Marks', 0, 100, 70)
attendance_rate = st.slider('Attendance Rate', 0, 100, 85)
assignments_completed = st.slider('Assignments Completed', 0, 100, 80)
research_publications = st.slider('Research Publications', 0, 50, 10)

# Preprocess input
input_data = pd.DataFrame([{
    'Department': le_department.transform([department])[0],
    'Subject': le_subject.transform([subject])[0],
    'Experience_Years': experience_years,
    'Student_Feedback': student_feedback,
    'Pass_Percentage': pass_percentage,
    'Average_Marks': average_marks,
    'Attendance_Rate': attendance_rate,
    'Assignments_Completed': assignments_completed,
    'Research_Publications': research_publications
}])

# Scale the input features
input_scaled = scaler.transform(input_data)

if st.button('Predict Performance'):
    prediction_encoded = model.predict(input_scaled)
    prediction_label = le_target.inverse_transform(prediction_encoded)
    st.success(f'Predicted Performance Rating: {prediction_label[0]}')
