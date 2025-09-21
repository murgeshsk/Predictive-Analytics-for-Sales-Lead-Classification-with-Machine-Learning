import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, roc_auc_score, make_scorer
from sklearn.model_selection import train_test_split, GridSearchCV
import numpy as np
import joblib
import gradio as gr
from datetime import datetime
import os
import re

def clean_organization_name(org):
    """
    Normalize organization names (train + test).
    Force canonical names: Infosys, TCS, IBM, etc.
    """
    if pd.isna(org):
        return "Unknown"
    
    org = str(org).strip().lower()
    org = re.sub(r'[^a-z0-9\s]', ' ', org)   # remove punctuation
    org = re.sub(r'\s+', ' ', org).strip()   # normalize spaces
    
    # Canonical mapping
    if "infy" in org or "infosys" in org:
        return "Infosys"
    if "infosys limited" in org or "infosys" in org:
        return "Infosys"
    if "tata consultancy services" in org or "tcs" in org:
        return "TCS"
    if "ibm" in org:
        return "IBM"
    
    # Default: title case
    return org.title()




# -------------------------
# Lead Scoring Functions
# -------------------------
def calculate_lead_score(probability):
    """Convert probability to lead score (0-100)"""
    return round(probability * 100, 1)

def categorize_lead_score(score):
    """Categorize lead score into meaningful groups"""
    if score >= 80:
        return "Hot Lead"
    elif score >= 60:
        return "Warm Lead"
    elif score >= 40:
        return "Moderate Lead"
    elif score >= 20:
        return "Cold Lead"
    else:
        return "Very Cold Lead"

# -------------------------
# Internal Model Training (Hidden from Client)
# -------------------------
def internal_train_model():
    """Train model internally using pre-defined training data"""
    
    try:
        # Path to your training data - Update this path as needed
        train_path = r"C:\Users\Anoop\Downloads\CRM_data\CRM_Data_RACE_REVA_University_19Aug24.csv"
        
        # For local testing, you can use a different path:
        # train_path = "training_data.csv"
        
        if not os.path.exists(train_path):
            print("⚠️ Training data not found. Please ensure training data is available.")
            return None
        
        print("🔄 Training model internally...")
        
        # Load and preprocess training data
        train_df = pd.read_csv(train_path)
        
        # Keep only required columns
        required_cols = ['Job Title', 'Organization', 'Work Experience', 'Program Interested in', 'Enrolment Status']
        train_df = train_df[required_cols]
        
        # Handle NaNs
        train_df.fillna("Unknown", inplace=True)
        # Clean organization names
        train_df['Organization'] = train_df['Organization'].apply(clean_organization_name)

        
        # Encode target variable
        train_df['Enrolment Status'] = train_df['Enrolment Status'].map({'YES': 1, 'NO': 0})
        train_df = train_df.dropna(subset=['Enrolment Status'])
        
        
        # Balance dataset
        yes_df = train_df[train_df['Enrolment Status'] == 1]
        no_df = train_df[train_df['Enrolment Status'] == 0]
        n_samples = min(len(yes_df), len(no_df))
        
        if n_samples == 0:
            print("❌ No valid samples for training")
            return None
        
        yes_df = yes_df.sample(n_samples, random_state=42)
        no_df = no_df.sample(n_samples, random_state=42)
        balanced_train_df = pd.concat([yes_df, no_df]).sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Prepare features
        feature_cols = ['Job Title', 'Organization', 'Work Experience', 'Program Interested in']
        TARGET = 'Enrolment Status'
        
        X_balanced = balanced_train_df[feature_cols]
        y_balanced = balanced_train_df[TARGET]
        
        # One-hot encode
        X_encoded = pd.get_dummies(X_balanced, drop_first=False)
        
        # Train-validation split
        X_train, X_val, y_train, y_val = train_test_split(
            X_encoded, y_balanced, test_size=0.2, stratify=y_balanced, random_state=42
        )
        
        # Grid Search optimization
        param_grid = {
            'max_depth': [None, 5, 10, 15, 20],
            'min_samples_split': [2, 10, 20, 50],
            'min_samples_leaf': [1, 5, 10, 20],
            'criterion': ['gini', 'entropy']
        }
        
        roc_auc_scorer = make_scorer(roc_auc_score, needs_proba=True)
        dt_model = DecisionTreeClassifier(random_state=42)
        
        grid_search = GridSearchCV(
            estimator=dt_model,
            param_grid=param_grid,
            scoring=roc_auc_scorer,
            cv=5,
            n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        
        # Validation
        y_val_proba = best_model.predict_proba(X_val)[:, 1]
        val_roc_auc = roc_auc_score(y_val, y_val_proba)
        
        # Save model
        model_data = {
            'model': best_model,
            'feature_columns': X_encoded.columns.tolist(),
            'best_params': grid_search.best_params_,
            'validation_auc': val_roc_auc,
            'trained_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'training_samples': len(balanced_train_df)
        }
        
        joblib.dump(model_data, "crm_model.pkl")
        print(f"✅ Model training completed! Validation AUC: {val_roc_auc:.4f}")
        
        return model_data
        
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        return None

# -------------------------
# Lead Scoring and Prediction Function
# -------------------------
def predict_and_score_leads(predict_file, min_score=0, category_filter="All"):
    """Generate lead scores for uploaded data with filtering options"""
    
    try:
        # Ensure model exists, train if necessary
        if not os.path.exists("crm_model.pkl"):
            model_data = internal_train_model()
            if model_data is None:
                return "❌ Model training failed. Please contact support.", None, None
        
        # Load trained model
        model_data = joblib.load("crm_model.pkl")
        model = model_data['model']
        feature_columns = model_data['feature_columns']
        
        # Load client's prediction data
        test_df = pd.read_csv(predict_file.name)
        
        
        # Check required columns
        required_cols = ['Registered Name', 'City', 'Job Title', 'Organization', 
                        'Work Experience', 'Program Interested in']
        
        missing_cols = [col for col in required_cols if col not in test_df.columns]
        if missing_cols:
            return f"❌ Missing required columns: {missing_cols}\n\nPlease ensure your CSV has: {required_cols}", None, None
        
        # Handle missing values
        test_df.fillna("Unknown", inplace=True)
        
        # Prepare features for prediction
        feature_cols = ['Job Title', 'Organization', 'Work Experience', 'Program Interested in']
        X_test = test_df[feature_cols]
        # Clean organization names in client data
        X_test['Organization'] = X_test['Organization'].apply(clean_organization_name)

        
        # One-hot encode
        X_test_encoded = pd.get_dummies(X_test, drop_first=False)
        
        # Align with training features
        for col in feature_columns:
            if col not in X_test_encoded.columns:
                X_test_encoded[col] = 0
        
        X_test_encoded = X_test_encoded[feature_columns]
        
        # Generate predictions
        test_proba = model.predict_proba(X_test_encoded)[:, 1]
        test_pred = model.predict(X_test_encoded)
        
        # Create results dataframe
        # results_df = test_df[required_cols].copy()
        # results_df['Predicted_Label'] = test_pred
        # results_df['Lead_Score'] = [calculate_lead_score(prob) for prob in test_proba]
        # results_df['Lead_Category'] = [categorize_lead_score(score) for score in results_df['Lead_Score']]
        # results_df['Remarks'] = ""  # Empty column for client remarks

        # Create results dataframe using cleaned Organization
        results_df = test_df[required_cols].copy()
        results_df['Organization'] = X_test['Organization']   # overwrite with cleaned version
        results_df['Predicted_Label'] = test_pred
        results_df['Lead_Score'] = [calculate_lead_score(prob) for prob in test_proba]
        results_df['Lead_Category'] = [categorize_lead_score(score) for score in results_df['Lead_Score']]
        results_df['Remarks'] = ""
        
        # Apply filters
        filtered_df = results_df[results_df['Lead_Score'] >= min_score]
        if category_filter != "All":
            filtered_df = filtered_df[filtered_df['Lead_Category'] == category_filter]
        
        # Sort by Lead Score (highest first)
        filtered_df = filtered_df.sort_values('Lead_Score', ascending=False).reset_index(drop=True)
        
        # Save results with timestamp
        output_filename = f"lead_scoring_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        filtered_df.to_csv(output_filename, index=False)
        
        # Create summary statistics
        hot_leads = len(results_df[results_df['Lead_Score'] >= 80])
        warm_leads = len(results_df[results_df['Lead_Score'] >= 60]) - hot_leads
        moderate_leads = len(results_df[(results_df['Lead_Score'] >= 40) & (results_df['Lead_Score'] < 60)])
        cold_leads = len(results_df[(results_df['Lead_Score'] >= 20) & (results_df['Lead_Score'] < 40)])
        very_cold_leads = len(results_df[results_df['Lead_Score'] < 20])
        
        summary = f"""
        ✅ **Lead Scoring Completed Successfully!**
        
        📊 **Lead Distribution:**
        - 🔥 Hot Leads (Score 80+): {hot_leads} ({hot_leads/len(results_df)*100:.1f}%)
        - 🌡️ Warm Leads (Score 60-79): {warm_leads} ({warm_leads/len(results_df)*100:.1f}%)
        - 😐 Moderate Leads (Score 40-59): {moderate_leads} ({moderate_leads/len(results_df)*100:.1f}%)
        - 🧊 Cold Leads (Score 20-39): {cold_leads} ({cold_leads/len(results_df)*100:.1f}%)
        - 🥶 Very Cold Leads (Score 0-19): {very_cold_leads} ({very_cold_leads/len(results_df)*100:.1f}%)
        
        📈 **Summary Statistics:**
        - Total Records Processed: {len(results_df)}
        - Average Lead Score: {results_df['Lead_Score'].mean():.1f}
        - Highest Lead Score: {results_df['Lead_Score'].max():.1f}
        - Filtered Results Shown: {len(filtered_df)}
        
        💾 **File Saved:** {output_filename}
        
        📝 **Next Steps:**
        1. Review the lead scores in the table below
        2. Add remarks for important leads
        3. Download the complete results CSV
        4. Focus sales efforts on Hot and Warm leads first
        """
        
        return summary, filtered_df, output_filename
        
    except Exception as e:
        return f"❌ Error processing data: {str(e)}", None, None

# -------------------------
# Update Remarks Function (for editable table)
# -------------------------
def update_lead_remarks(updated_data):
    """Save updated remarks when user edits the table"""
    try:
        if updated_data is not None and len(updated_data) > 0:
            updated_df = pd.DataFrame(updated_data)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"updated_lead_results_{timestamp}.csv"
            updated_df.to_csv(filename, index=False)
            return f"✅ Remarks updated and saved to: {filename}"
        else:
            return "⚠️ No data to save"
    except Exception as e:
        return f"❌ Error saving remarks: {str(e)}"

# -------------------------
# Gradio Interface
# -------------------------
def create_interface():
    """Create the simplified Gradio interface"""
    
    with gr.Blocks(title="CRM Lead Scoring System", theme=gr.themes.Soft()) as demo:
        
        # Header
        gr.Markdown("""
        # 🎯 CRM Lead Scoring System
        **AI-Powered Lead Scoring & Priority Management**
        
        Upload your prospect data and get instant lead scores with actionable insights.
        
        ---
        """)
        
        with gr.Tabs():
            
            # Main Tab: Lead Scoring & Results
            with gr.Tab("📈 Lead Scoring & Results"):
                
                gr.Markdown("## Upload Your Prospect Data")
                gr.Markdown("""
                **Required CSV Columns:** `Registered Name`, `City`, `Job Title`, `Organization`, `Work Experience`, `Program Interested in`
                
                The system will automatically score each lead from 0-100 and categorize them for priority follow-up.
                """)
                
                with gr.Row():
                    with gr.Column(scale=1):
                        # File Upload Section
                        predict_file = gr.File(
                            label="📁 Upload Prospect Data (CSV Only)", 
                            file_types=[".csv"],
                            file_count="single"
                        )
                        
                        # Filtering Options
                        gr.Markdown("### 🎛️ Filtering Options")
                        
                        min_score_slider = gr.Slider(
                            minimum=0, 
                            maximum=100, 
                            value=0, 
                            step=5,
                            label="🎯 Minimum Lead Score Threshold",
                            info="Show only leads above this score"
                        )
                        
                        category_dropdown = gr.Dropdown(
                            choices=["All", "Hot Lead", "Warm Lead", "Moderate Lead", "Cold Lead", "Very Cold Lead"],
                            value="All",
                            label="📊 Lead Category Filter",
                            info="Filter by lead quality category"
                        )
                        
                        # Action Button
                        predict_btn = gr.Button(
                            "🚀 Generate Lead Scores", 
                            variant="primary", 
                            size="lg",
                            scale=1
                        )
                    
                    with gr.Column(scale=2):
                        # Results Summary
                        predict_output = gr.Textbox(
                            label="📊 Lead Scoring Results", 
                            lines=20,
                            max_lines=25,
                            info="Detailed breakdown of your lead scoring results"
                        )
                
                # Results Section
                gr.Markdown("## 📋 Detailed Lead Results")
                gr.Markdown("**Instructions:** Review the scores, add remarks for important leads, then download the complete results.")
                
                # Editable Results Table
                results_table = gr.Dataframe(
                    label="🎯 Lead Scoring Results (Editable Remarks Column)",
                    interactive=True,
                    wrap=True,
                    max_height=500,
                    value=None
                )
                
                # Download and Save Section  
                with gr.Row():
                    download_file = gr.File(
                        label="💾 Download Complete Results CSV",
                        interactive=False
                    )
                    
                    save_remarks_btn = gr.Button(
                        "💾 Save Updated Remarks", 
                        variant="secondary",
                        size="sm"
                    )
                
                save_status = gr.Textbox(
                    label="💾 Save Status",
                    lines=2,
                    interactive=False
                )
                
                # Wire up the main prediction function
                predict_btn.click(
                    fn=predict_and_score_leads,
                    inputs=[predict_file, min_score_slider, category_dropdown],
                    outputs=[predict_output, results_table, download_file]
                )
                
                # Wire up the save remarks function
                save_remarks_btn.click(
                    fn=update_lead_remarks,
                    inputs=[results_table],
                    outputs=[save_status]
                )
            
            # Instructions Tab
            with gr.Tab("📋 Instructions"):
                gr.Markdown("""
                ## 📖 How to Use the CRM Lead Scoring System
                
                ### 🔸 Step 1: Prepare Your Data
                
                Create a CSV file with these **required columns**:
                - **Registered Name**: Full name of the prospect
                - **City**: Location/city of the prospect  
                - **Job Title**: Current job title
                - **Organization**: Company/organization name
                - **Work Experience**: Work experience (any format)
                - **Program Interested in**: Program or service they're interested in
                
                ### 🔸 Step 2: Upload and Score
                1. Upload your CSV file using the file uploader
                2. Set your filtering preferences (minimum score, category)
                3. Click "Generate Lead Scores"
                4. Review the detailed results summary
                
                ### 🔸 Step 3: Review and Add Remarks
                1. Examine the lead scores in the results table
                2. Click on the "Remarks" column to add notes for important leads
                3. Use remarks to note follow-up actions, special considerations, etc.
                4. Click "Save Updated Remarks" to preserve your notes
                
                ### 🔸 Step 4: Download and Take Action
                1. Download the complete results CSV with your remarks
                2. Use the CSV in your CRM system or for sales team distribution
                3. Prioritize follow-up based on lead categories
                
                ---
                
                ## 🎯 Lead Score Interpretation
                
                | Score Range | Category | Priority | Action |
                |-------------|----------|----------|---------|
                | **80-100** | 🔥 Hot Lead | **Immediate** | Call within 24 hours, assign to top sales rep |
                | **60-79** | 🌡️ Warm Lead | **High** | Follow up within 2-3 days, personalized outreach |
                | **40-59** | 😐 Moderate Lead | **Medium** | Standard follow-up sequence, nurture campaign |
                | **20-39** | 🧊 Cold Lead | **Low** | Add to long-term nurture, minimal resources |
                | **0-19** | 🥶 Very Cold Lead | **Archive** | Long-term nurture or remove from active pipeline |
                
                ---
                
                ## 💡 Pro Tips for Best Results
                
                - **Data Quality**: Ensure consistent formatting in your CSV
                - **Complete Information**: More complete data = more accurate scores
                - **Regular Updates**: Re-score leads as you gather more information
                - **Team Collaboration**: Use remarks to share insights between team members
                - **Track Performance**: Monitor conversion rates by lead score ranges
                - **Feedback Loop**: Note which high-scoring leads actually convert
                
                ---
                
                ## ⚙️ Technical Details
                
                - **Model**: Decision Tree with Grid Search optimization
                - **Training**: Continuously updated with historical enrollment data
                - **Features**: Job title, organization, experience, program interest
                - **Scoring**: Probability-based scoring (0-100 scale)
                - **Privacy**: All processing done locally, no data transmitted
                """)
        
        # Footer
        gr.Markdown("""
        ---
        ### 🚀 **Powered by Advanced Machine Learning**
        *Built with Gradio, scikit-learn & Grid Search Optimization*
        """)
    
    return demo

# -------------------------
# Application Startup
# -------------------------
if __name__ == "__main__":
    
    print("🚀 Starting CRM Lead Scoring System...")
    
    # Check/train model on startup
    if not os.path.exists("crm_model.pkl"):
        print("🔄 No existing model found. Training model...")
        model_data = internal_train_model()
        if model_data:
            print(f"✅ Model ready! Validation AUC: {model_data['validation_auc']:.4f}")
        else:
            print("⚠️ Model training failed. Will attempt training on first use.")
    else:
        model_data = joblib.load("crm_model.pkl")
        print(f"✅ Existing model loaded! Trained: {model_data.get('trained_date', 'Unknown')}")
    
    # Create and launch interface - FIXED LAUNCH PARAMETERS
    demo = create_interface()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        debug=False
    )
