# NEW-2
import streamlit as st
import pickle
import pandas as pd
import plotly.graph_objects as go
import numpy as np
from print import generate_report
import openai


# ----------------------------
# Load & clean data
# ----------------------------
def get_clean_data():
    data = pd.read_csv("data/data.csv")
    data = data.drop(['Unnamed: 32', 'id'], axis=1)
    data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})
    return data

# ----------------------------
# Sidebar with collapsible sections
# ----------------------------
def add_sidebar():
    st.sidebar.header("Cell Nuclei Measurements")
    data = get_clean_data()

    # Organize sliders into categories
    mean_sliders = [
        ("Radius (mean)", "radius_mean"),
        ("Texture (mean)", "texture_mean"),
        ("Perimeter (mean)", "perimeter_mean"),
        ("Area (mean)", "area_mean"),
        ("Smoothness (mean)", "smoothness_mean"),
        ("Compactness (mean)", "compactness_mean"),
        ("Concavity (mean)", "concavity_mean"),
        ("Concave points (mean)", "concave points_mean"),
        ("Symmetry (mean)", "symmetry_mean"),
        ("Fractal dimension (mean)", "fractal_dimension_mean")
    ]
    se_sliders = [
        ("Radius (se)", "radius_se"),
        ("Texture (se)", "texture_se"),
        ("Perimeter (se)", "perimeter_se"),
        ("Area (se)", "area_se"),
        ("Smoothness (se)", "smoothness_se"),
        ("Compactness (se)", "compactness_se"),
        ("Concavity (se)", "concavity_se"),
        ("Concave points (se)", "concave points_se"),
        ("Symmetry (se)", "symmetry_se"),
        ("Fractal dimension (se)", "fractal_dimension_se")
    ]
    worst_sliders = [
        ("Radius (worst)", "radius_worst"),
        ("Texture (worst)", "texture_worst"),
        ("Perimeter (worst)", "perimeter_worst"),
        ("Area (worst)", "area_worst"),
        ("Smoothness (worst)", "smoothness_worst"),
        ("Compactness (worst)", "compactness_worst"),
        ("Concavity (worst)", "concavity_worst"),
        ("Concave points (worst)", "concave points_worst"),
        ("Symmetry (worst)", "symmetry_worst"),
        ("Fractal dimension (worst)", "fractal_dimension_worst")
    ]

    input_dict = {}

    # Mean
    with st.sidebar.expander("Mean Measurements", expanded=True):
        for label, key in mean_sliders:
            st.markdown(f"<div class='slider-label'>{label}</div>", unsafe_allow_html=True)
            input_dict[key] = st.slider("", 0.0, float(data[key].max()), float(data[key].mean()))

    # Standard Error
    with st.sidebar.expander("Standard Error (SE)"):
        for label, key in se_sliders:
            st.markdown(f"<div class='slider-label'>{label}</div>", unsafe_allow_html=True)
            input_dict[key] = st.slider("", 0.0, float(data[key].max()), float(data[key].mean()))

    # Worst
    with st.sidebar.expander("Worst Measurements"):
        for label, key in worst_sliders:
            st.markdown(f"<div class='slider-label'>{label}</div>", unsafe_allow_html=True)
            input_dict[key] = st.slider("", 0.0, float(data[key].max()), float(data[key].mean()))

    return input_dict

# ----------------------------
# Scale input values for radar chart
# ----------------------------

def get_scaled_values(input_dict):
    data = get_clean_data()
    X = data.drop(['diagnosis'], axis=1)
    scaled_dict = {}
    for key, value in input_dict.items():
        min_val = X[key].min()
        max_val = X[key].max()
        scaled_dict[key] = (value - min_val) / (max_val - min_val)
    return scaled_dict

# ----------------------------
# Upgraded radar chart
# ----------------------------

def get_radar_chart(input_data):
    input_data = get_scaled_values(input_data)
    categories = ['Radius', 'Texture', 'Perimeter', 'Area',
                  'Smoothness', 'Compactness', 'Concavity', 'Concave Points',
                  'Symmetry', 'Fractal Dimension']

    fig = go.Figure()

    trace_styles = {
        "Mean": {"line": "rgba(255,99,132,1)", "fill": "rgba(255,99,132,0.25)"},
        "SE": {"line": "rgba(54,162,235,1)", "fill": "rgba(54,162,235,0.25)"},
        "Worst": {"line": "rgba(255,206,86,1)", "fill": "rgba(255,206,86,0.25)"}
    }

    traces = {
        "Mean": [
            input_data['radius_mean'], input_data['texture_mean'], input_data['perimeter_mean'],
            input_data['area_mean'], input_data['smoothness_mean'], input_data['compactness_mean'],
            input_data['concavity_mean'], input_data['concave points_mean'], input_data['symmetry_mean'],
            input_data['fractal_dimension_mean']
        ],
        "SE": [
            input_data['radius_se'], input_data['texture_se'], input_data['perimeter_se'], input_data['area_se'],
            input_data['smoothness_se'], input_data['compactness_se'], input_data['concavity_se'],
            input_data['concave points_se'], input_data['symmetry_se'], input_data['fractal_dimension_se']
        ],
        "Worst": [
            input_data['radius_worst'], input_data['texture_worst'], input_data['perimeter_worst'],
            input_data['area_worst'], input_data['smoothness_worst'], input_data['compactness_worst'],
            input_data['concavity_worst'], input_data['concave points_worst'], input_data['symmetry_worst'],
            input_data['fractal_dimension_worst']
        ]
    }

    for name, r_values in traces.items():
        style = trace_styles[name]
        fig.add_trace(go.Scatterpolar(
            r=r_values,
            theta=categories,
            fill='toself',
            name=name,
            line=dict(color=style["line"], width=3),
            fillcolor=style["fill"],
            marker=dict(size=10, color=style["line"], line=dict(color='white', width=1)),
            hovertemplate="<b>%{theta}</b><br>%{r:.2f} (" + name + ")<extra></extra>"
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0,1], gridcolor='rgba(255,255,255,0.1)'),
            angularaxis=dict(tickfont=dict(size=12))
        ),
        template='plotly_dark',
        title=dict(text="Cell Nuclei Radar Chart", x=0.4, font=dict(size=18, color="white")),
        legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"),
        margin=dict(l=50,r=50,t=80,b=50),
        transition=dict(duration=500, easing='cubic-in-out')
    )
    return fig

# ----------------------------
# Prediction card
# ----------------------------
# def add_predictions(input_data):

def add_predictions(input_data):
    model = pickle.load(open("model/model.pkl","rb"))
    scaler = pickle.load(open("model/scaler.pkl","rb"))

    input_array = np.array(list(input_data.values())).reshape(1,-1)
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)
    prob = model.predict_proba(input_scaled)[0]

    if prediction[0]==0:
        status = "Benign"
        color = "#2ecc71" # green
    else:
        status = "Malignant"
        color = "#e74c3c" # red

    html_card = f"""
    <div class='prediction-card' style='border-left:5px solid {color};'>
        <h3 style='color:{color};'>{status}</h3>
        <div style='background:#eee; border-radius:10px; overflow:hidden; height:20px; margin-bottom:5px;'>
            <div style='width:{prob[0]*100}%; background:{color}; height:100%;'></div>
        </div>
        <small>Probability of Benign: {prob[0]:.2f}</small><br>
        <small>Probability of Malignant: {prob[1]:.2f}</small>
    </div>
    """
    st.markdown(html_card, unsafe_allow_html=True)
    # insert_data_into_db(input_data, prediction[0], prob)

    # st.write("⚠️ Note: This tool assists medical professionals but is not a substitute for a formal diagnosis.")

    # ---- PDF Report ----
    pdf_buffer = generate_report(input_data, prediction[0], prob)
    st.download_button(
        label="🖨️ Download Report",
        data=pdf_buffer,
        file_name="breast_cancer_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

    st.write("⚠️ This tool assists medical professionals but is not a substitute for formal diagnosis.")

    return prediction, prob



import mysql.connector
from mysql.connector import Error

def insert_data_into_db(input_data, prediction, prob):
    try:
        conn = mysql.connector.connect(
            host="localhost",
            user="root",
            password="",  # default XAMPP MySQL password is empty
            database="breast_cancer_db"
        )
        cursor = conn.cursor()
        query = """
        INSERT INTO predictions (
            mean_radius, mean_texture, mean_perimeter, mean_area,
            mean_smoothness, mean_compactness, mean_concavity,
            mean_concave_points, mean_symmetry, mean_fractal_dimension,
            prediction, probability_benign, probability_malignant
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        values = (
            input_data['radius_mean'], input_data['texture_mean'], input_data['perimeter_mean'],
            input_data['area_mean'], input_data['smoothness_mean'], input_data['compactness_mean'],
            input_data['concavity_mean'], input_data['concave points_mean'],
            input_data['symmetry_mean'], input_data['fractal_dimension_mean'],
            "Benign" if prediction == 0 else "Malignant",
            prob[0], prob[1]
        )
        cursor.execute(query, values)
        conn.commit()
        conn.close()
        # st.success("✅ Prediction successfully saved to database.")
    except Error as e:
        st.error(f"❌ Error saving to database: {e}")


def view_history():
    import mysql.connector
    from mysql.connector import Error
    import pandas as pd
    try:
        conn = mysql.connector.connect(
            host="localhost",
            user="root",
            password="",
            database="breast_cancer_db"
        )
        df = pd.read_sql("SELECT * FROM predictions ORDER BY created_at DESC", conn)
        st.subheader("📜 Prediction History")
        st.dataframe(df)
        conn.close()
    except Error as e:
        st.error(f"❌ Error fetching history: {e}")



# ----------------------------
# Main App
# ----------------------------

def main():
    st.set_page_config(page_title="Breast Cancer Predictor", page_icon=":female-doctor:", layout="wide")

    # Load CSS
    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

    # Header
    st.markdown("""
    <div style='background: linear-gradient(90deg, #4b6cb7, #182848); padding:20px; border-radius:10px; text-align:center;'>
        <h1 style='color:white;'>Breast Cancer Predictor</h1>
        <p style='color:#ddd;'>Input cell nucleus measurements to predict whether a mass is benign or malignant.</p>
    </div>
    """, unsafe_allow_html=True)

    input_data = add_sidebar()

    col1, col2 = st.columns([3,1])
    with col1:
        radar_chart = get_radar_chart(input_data)
        st.markdown("<div class='chart-card'>", unsafe_allow_html=True)
        st.plotly_chart(radar_chart, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        # Get prediction and probability from add_predictions
        prediction, prob = add_predictions(input_data)
         
        st.markdown(""" <style> /* Change color of the Save Data button */ div.stButton > button:first-child {
        background-color: #2ecc71;  /* Change this to any color you want */
        color: white;               /* Text color */ } </style> """, unsafe_allow_html=True)



        # Save Data Button
        if st.button("💾 Save Data"):
            insert_data_into_db(input_data, prediction[0], prob)
            st.success("✅ Prediction successfully saved to database.")
    




# Footer
st.markdown("""
    <div style='text-align:center; color:#888; margin-top:20px; font-size:12px;'>
        ⚠️ This app assists medical professionals but is not a substitute for formal diagnosis.
    </div>
    """, unsafe_allow_html=True)

if __name__=="__main__":
    main()

