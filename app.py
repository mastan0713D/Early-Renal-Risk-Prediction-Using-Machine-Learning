import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set page config
st.set_page_config(
    page_title="Kidney Disease Predictor Pro",
    page_icon="🧠",
    layout="wide"
)

@st.cache_resource
def load_model():
    """Load the final trained model and preprocessing objects"""
    try:
        model = joblib.load('model/final_model.pkl')
        scaler = joblib.load('model/final_scaler.pkl')
        encoders = joblib.load('model/final_encoder.pkl')
        feature_names = joblib.load('model/final_features.pkl')
        return model, scaler, encoders, feature_names
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None, None

def create_enhanced_input_form():
    """Create a comprehensive input form with ALL required features"""
    
    st.sidebar.header("🔍 Patient Medical Information")
    
    # Personal Information
    st.sidebar.subheader("Personal Details")
    age = st.sidebar.number_input("Age", 0, 120, 50)
    bmi = st.sidebar.number_input("BMI", 10.0, 50.0, 25.0, 0.1)
    
    # Vital Signs
    st.sidebar.subheader("Vital Signs")
    blood_pressure = st.sidebar.number_input("Blood Pressure (mm/Hg)", 50, 250, 120)
    specific_gravity = st.sidebar.number_input("Specific Gravity of Urine", 1.000, 1.050, 1.020, 0.001)
    
    # Urine Analysis
    st.sidebar.subheader("Urine Analysis")
    albumin = st.sidebar.slider("Albumin in Urine", 0, 5, 0)
    sugar = st.sidebar.slider("Sugar in Urine", 0, 5, 0)
    
    # Urine Microscopy
    red_blood_cells = st.sidebar.selectbox("Red Blood Cells in Urine", ["normal", "abnormal"])
    pus_cells = st.sidebar.selectbox("Pus Cells in Urine", ["normal", "abnormal"])
    pus_cell_clumps = st.sidebar.selectbox("Pus Cell Clumps", ["not present", "present"])
    bacteria = st.sidebar.selectbox("Bacteria in Urine", ["not present", "present"])
    
    # Blood Tests
    st.sidebar.subheader("Blood Test Results")
    blood_glucose = st.sidebar.number_input("Random Blood Glucose (mg/dl)", 50, 500, 100)
    blood_urea = st.sidebar.number_input("Blood Urea (mg/dl)", 0, 300, 30)
    serum_creatinine = st.sidebar.number_input("Serum Creatinine (mg/dl)", 0.0, 20.0, 1.0, 0.1)
    sodium = st.sidebar.number_input("Sodium Level (mEq/L)", 100, 160, 140)
    potassium = st.sidebar.number_input("Potassium Level (mEq/L)", 2.0, 8.0, 4.0, 0.1)
    hemoglobin = st.sidebar.number_input("Hemoglobin Level (gms)", 5.0, 20.0, 14.0, 0.1)
    
    # Blood Cell Counts
    packed_cell_volume = st.sidebar.number_input("Packed Cell Volume (%)", 10, 80, 40)
    white_blood_cell_count = st.sidebar.number_input("White Blood Cell Count", 1000, 20000, 7000)
    red_blood_cell_count = st.sidebar.number_input("Red Blood Cell Count (millions/cumm)", 2.0, 8.0, 5.0, 0.1)
    
    # Medical History
    st.sidebar.subheader("Medical History")
    hypertension = st.sidebar.selectbox("Hypertension", ["no", "yes"])
    diabetes = st.sidebar.selectbox("Diabetes Mellitus", ["no", "yes"])
    coronary_artery_disease = st.sidebar.selectbox("Coronary Artery Disease", ["no", "yes"])
    appetite = st.sidebar.selectbox("Appetite", ["good", "poor"])
    pedal_edema = st.sidebar.selectbox("Pedal Edema", ["no", "yes"])
    anemia = st.sidebar.selectbox("Anemia", ["no", "yes"])
    
    # Family History & Lifestyle
    family_history = st.sidebar.selectbox("Family History of CKD", ["no", "yes"])
    smoking_status = st.sidebar.selectbox("Smoking Status", ["no", "yes"])
    physical_activity = st.sidebar.selectbox("Physical Activity Level", ["low", "moderate", "high"])
    
    # Kidney Function Parameters
    st.sidebar.subheader("Kidney Function Parameters")
    egfr = st.sidebar.number_input("Estimated Glomerular Filtration Rate (eGFR)", 0.0, 150.0, 90.0, 1.0)
    urine_protein_ratio = st.sidebar.number_input("Urine Protein-to-Creatinine Ratio", 0.0, 10.0, 0.5, 0.1)
    urine_output = st.sidebar.number_input("Urine Output (ml/day)", 0, 5000, 1500)
    
    # Additional Medical Parameters
    st.sidebar.subheader("Additional Parameters")
    serum_albumin = st.sidebar.number_input("Serum Albumin Level", 1.0, 6.0, 4.0, 0.1)
    cholesterol = st.sidebar.number_input("Cholesterol Level", 100.0, 400.0, 180.0, 1.0)
    pth = st.sidebar.number_input("Parathyroid Hormone (PTH) Level", 10.0, 200.0, 40.0, 1.0)
    serum_calcium = st.sidebar.number_input("Serum Calcium Level", 6.0, 12.0, 9.0, 0.1)
    serum_phosphate = st.sidebar.number_input("Serum Phosphate Level", 1.0, 8.0, 3.5, 0.1)
    
    # Duration and Other Parameters
    diabetes_duration = st.sidebar.number_input("Duration of Diabetes (years)", 0, 50, 0)
    hypertension_duration = st.sidebar.number_input("Duration of Hypertension (years)", 0, 50, 0)
    cystatin_c = st.sidebar.number_input("Cystatin C Level", 0.1, 5.0, 1.0, 0.1)
    urinary_sediment = st.sidebar.selectbox("Urinary Sediment Microscopy", ["normal", "abnormal"])
    crp = st.sidebar.number_input("C-reactive Protein (CRP) Level", 0.1, 20.0, 1.0, 0.1)
    il6 = st.sidebar.number_input("Interleukin-6 (IL-6) Level", 0.1, 20.0, 5.0, 0.1)
    
    # Calculate BMI Category
    if bmi < 18.5:
        bmi_category = 'Underweight'
    elif bmi < 25:
        bmi_category = 'Normal'
    elif bmi < 30:
        bmi_category = 'Overweight'
    else:
        bmi_category = 'Obese'
    
    # Calculate Age Group
    if age <= 30:
        age_group = 'Young'
    elif age <= 45:
        age_group = 'Adult'
    elif age <= 60:
        age_group = 'Middle'
    else:
        age_group = 'Senior'
    
    # Calculate BP Category
    if blood_pressure < 90:
        bp_category = 'Low'
    elif blood_pressure < 120:
        bp_category = 'Normal'
    elif blood_pressure < 140:
        bp_category = 'High'
    else:
        bp_category = 'Very High'
    
    # Calculate Kidney Risk Score
    kidney_risk_score = (
        serum_creatinine * 0.3 +
        blood_urea * 0.2 +
        albumin * 0.2 +
        age * 0.1 +
        blood_pressure * 0.1 +
        blood_glucose * 0.1
    )
    
    # Create COMPLETE input dictionary
    input_data = {
        # Personal & Vital
        'Age of the patient': age,
        'Blood pressure (mm/Hg)': blood_pressure,
        'Specific gravity of urine': specific_gravity,
        
        # Urine Analysis
        'Albumin in urine': albumin,
        'Sugar in urine': sugar,
        'Red blood cells in urine': red_blood_cells,
        'Pus cells in urine': pus_cells,
        'Pus cell clumps in urine': pus_cell_clumps,
        'Bacteria in urine': bacteria,
        
        # Blood Tests
        'Random blood glucose level (mg/dl)': blood_glucose,
        'Blood urea (mg/dl)': blood_urea,
        'Serum creatinine (mg/dl)': serum_creatinine,
        'Sodium level (mEq/L)': sodium,
        'Potassium level (mEq/L)': potassium,
        'Hemoglobin level (gms)': hemoglobin,
        
        # Blood Cell Counts
        'Packed cell volume (%)': packed_cell_volume,
        'White blood cell count (cells/cumm)': white_blood_cell_count,
        'Red blood cell count (millions/cumm)': red_blood_cell_count,
        
        # Medical History
        'Hypertension (yes/no)': hypertension,
        'Diabetes mellitus (yes/no)': diabetes,
        'Coronary artery disease (yes/no)': coronary_artery_disease,
        'Appetite (good/poor)': appetite,
        'Pedal edema (yes/no)': pedal_edema,
        'Anemia (yes/no)': anemia,
        
        # Family & Lifestyle
        'Family history of chronic kidney disease': family_history,
        'Smoking status': smoking_status,
        'Body Mass Index (BMI)': bmi,
        'Physical activity level': physical_activity,
        
        # Kidney Function
        'Estimated Glomerular Filtration Rate (eGFR)': egfr,
        'Urine protein-to-creatinine ratio': urine_protein_ratio,
        'Urine output (ml/day)': urine_output,
        
        # Additional Parameters
        'Serum albumin level': serum_albumin,
        'Cholesterol level': cholesterol,
        'Parathyroid hormone (PTH) level': pth,
        'Serum calcium level': serum_calcium,
        'Serum phosphate level': serum_phosphate,
        'Duration of diabetes mellitus (years)': diabetes_duration,
        'Duration of hypertension (years)': hypertension_duration,
        'Cystatin C level': cystatin_c,
        'Urinary sediment microscopy results': urinary_sediment,
        'C-reactive protein (CRP) level': crp,
        'Interleukin-6 (IL-6) level': il6,
        
        # Engineered Features
        'BMI_Category': bmi_category,
        'Age_Group': age_group,
        'BP_Category': bp_category,
        'Kidney_Risk_Score': kidney_risk_score
    }
    
    return input_data

def main():
    st.title("🧠 Kidney Disease Prediction System Pro")
    st.markdown("""
    **Enhanced Model with 90%+ Accuracy**  
    Predict kidney disease risk based on comprehensive medical data.
    """)
    
    # Load model
    with st.spinner("Loading enhanced prediction model..."):
        model, scaler, encoders, feature_names = load_model()
    
    if model is None:
        st.error("❌ Please run the enhanced training script first!")
        st.info("Run: `python enhanced_training.py` in your command prompt")
        return
    
    # Create input form
    input_data = create_enhanced_input_form()
    
    if st.sidebar.button("🔍 Predict Kidney Disease", type="primary", use_container_width=True):
        with st.spinner("Analyzing patient data with enhanced model..."):
            try:
                # Convert to DataFrame
                input_df = pd.DataFrame([input_data])
                
                # Encode categorical variables
                for col in input_df.columns:
                    if col in encoders and col != 'Target':
                        input_df[col] = encoders[col].transform(input_df[col].astype(str))
                
                # Ensure correct column order
                input_df = input_df[feature_names]
                
                # Scale features
                input_scaled = scaler.transform(input_df)
                
                # Make prediction
                prediction = model.predict(input_scaled)[0]
                probability = model.predict_proba(input_scaled)[0]
                
                # Get class name
                class_name = encoders['Target'].inverse_transform([prediction])[0]
                confidence = probability[prediction]
                
                # Display results
                st.success("✅ Enhanced Prediction Completed!")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Prediction Result")
                    
                    if class_name == "No_Disease":
                        st.success(f"## 🟢 {class_name}")
                        st.balloons()
                    elif class_name == "Low_Risk":
                        st.warning(f"## 🟡 {class_name}")
                    else:
                        st.error(f"## 🔴 {class_name}")
                    
                    st.metric("Model Confidence", f"{confidence:.1%}")
                    
                    # Show risk level
                    if confidence > 0.9:
                        st.info("🎯 **High Confidence Prediction**")
                    elif confidence > 0.7:
                        st.info("📊 **Good Confidence Prediction**")
                    else:
                        st.warning("⚠️ **Moderate Confidence - Please verify**")
                
                with col2:
                    st.subheader("Risk Probabilities")
                    for i, prob in enumerate(probability):
                        condition = encoders['Target'].classes_[i]
                        color = "🟢" if condition == "No_Disease" else "🟡" if condition == "Low_Risk" else "🔴"
                        st.write(f"{color} **{condition}**: {prob:.1%}")
                        st.progress(int(prob * 100))
                
                # Enhanced Health recommendations
                st.subheader("💡 Enhanced Health Recommendations")
                if class_name == "No_Disease":
                    st.info("""
                    ✅ **Excellent Kidney Health:**
                    - Continue your healthy lifestyle
                    - Maintain regular exercise (30 mins daily)
                    - Balanced diet with adequate protein
                    - Stay hydrated (2-3 liters water daily)
                    - Annual comprehensive health checkups
                    - Monitor blood pressure weekly
                    """)
                elif class_name == "Low_Risk":
                    st.warning("""
                    ⚠️ **Moderate Kidney Risk:**
                    - **Schedule doctor appointment within 2 weeks**
                    - Comprehensive kidney function tests needed
                    - Strict blood pressure control (<130/80 mmHg)
                    - Blood sugar management if diabetic
                    - Reduce salt intake (<2g daily)
                    - Avoid NSAIDs and nephrotoxic medications
                    - Regular urine protein monitoring
                    """)
                else:
                    st.error("""
                    🚨 **High Kidney Risk - Immediate Action Required:**
                    - **Urgent medical consultation needed**
                    - Comprehensive nephrology evaluation
                    - Strict blood pressure control
                    - Diabetes management with endocrinologist
                    - Dietary consultation for kidney-friendly diet
                    - Regular kidney function monitoring
                    - Consider medication review
                    - Possible referral to nephrologist
                    """)
                    
                # Additional insights
                st.subheader("📊 Key Risk Factors")
                risk_factors = []
                if input_data['Serum creatinine (mg/dl)'] > 1.2:
                    risk_factors.append("Elevated Serum Creatinine")
                if input_data['Blood urea (mg/dl)'] > 40:
                    risk_factors.append("High Blood Urea")
                if input_data['Albumin in urine'] > 1:
                    risk_factors.append("Protein in Urine")
                if input_data['Blood pressure (mm/Hg)'] > 140:
                    risk_factors.append("High Blood Pressure")
                if input_data['Random blood glucose level (mg/dl)'] > 200:
                    risk_factors.append("Elevated Blood Sugar")
                
                if risk_factors:
                    st.write("Identified risk factors:")
                    for factor in risk_factors:
                        st.write(f"• {factor}")
                else:
                    st.write("No major risk factors identified")
                    
            except Exception as e:
                st.error(f"❌ Prediction error: {str(e)}")
                st.info("Please ensure all fields are filled correctly")

if __name__ == "__main__":
    main()