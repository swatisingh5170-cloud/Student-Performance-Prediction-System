
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from src.prediction import predict_student_performance
from src.evaluation import (
    evaluate_saved_model,
    evaluate_model_comparison,
    evaluate_cross_validation
)

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# ================= CUSTOM CSS =================

st.markdown("""
<style>
.stApp {
    background: #eaf0f8;
    color: #142b49;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: #142b49 !important;
    font-weight: 750 !important;
}

.stMarkdown p, .stMarkdown li {
    color: #263b55 !important;
    font-size: 16px !important;
}

.stCaptionContainer p {
    color: #263b55 !important;
    font-size: 14px !important;
}

.main-title {
    background: linear-gradient(110deg, #142b49, #245b8f);
    padding: 28px;
    border-radius: 15px;
    text-align: center;
    color: white !important;
    font-size: 32px;
    font-weight: 800;
}

.subtitle {
    text-align: center;
    color: #263b55 !important;
    font-size: 17px;
    margin: 15px 0 25px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #c5d5e8;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetricLabel"] {
    color: #263b55 !important;
    font-size: 15px !important;
}

div[data-testid="stMetricValue"] {
    color: #142b49 !important;
    font-size: 30px !important;
    font-weight: 750 !important;
}

section[data-testid="stSidebar"] {
    background: #142b49;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] strong {
    color: white !important;
}

section[data-testid="stSidebar"] p {
    font-size: 15px !important;
}

div[data-testid="stForm"] {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #c5d5e8;
}

.stFormSubmitButton button {
    background: #087e8b;
    color: white;
    font-weight: 700;
    border-radius: 8px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #b8c9dc;
    border-radius: 10px;
}

label, .stSelectbox label, .stNumberInput label {
    color: #142b49 !important;
    font-weight: 600 !important;
}

.footer {
    text-align: center;
    padding: 20px;
    color: #263b55;
}
</style>
""", unsafe_allow_html=True)


# ================= HELPER FUNCTIONS =================

@st.cache_data
def get_evaluation():
    return evaluate_saved_model()


@st.cache_data
def get_comparison():
    return evaluate_model_comparison()


@st.cache_data
def get_cv():
    return evaluate_cross_validation()


def choose(label, options, descriptions=None):
    return st.selectbox(
        label,
        options,
        format_func=lambda value: (
            descriptions.get(value, str(value))
            if descriptions else str(value)
        )
    )


def yes_no(label):
    return choose(label, ["yes", "no"], {
        "yes": "Yes",
        "no": "No"
    })


def show_static_bar_chart(data, title, xlabel):
    """Display a compact, readable horizontal bar chart."""

    data = data.sort_values(ascending=True)

    fig, ax = plt.subplots(
        figsize=(10, max(3.2, len(data) * 0.42))
    )

    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    bars = ax.barh(
        data.index.astype(str),
        data.values,
        color="#1976c9",
        height=0.38
    )

    ax.set_title(
        title,
        fontsize=16,
        fontweight="bold",
        color="#142b49",
        pad=15
    )

    ax.set_xlabel(
        xlabel,
        fontsize=12,
        fontweight="bold",
        color="#142b49"
    )

    ax.tick_params(axis="y", labelsize=10, colors="#142b49")
    ax.tick_params(axis="x", labelsize=10, colors="#142b49")

    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    for bar, value in zip(bars, data.values):
        ax.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            f"  {value:.3f}",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#142b49"
        )

    for spine in ax.spines.values():
        spine.set_color("#c5d5e8")

    ax.margins(x=0.18)
    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ================= SIDEBAR =================

st.sidebar.markdown("""
## 🎓 About This Project

An application using Machine Learning
to estimate student final grades.

---

**Dataset:** UCI Student Performance

**Selected Model:** Random Forest

**Technology:** Python, Pandas, Scikit-learn, Streamlit

**Grade Scale:** 0–20
""")


# ================= HEADER =================

st.markdown("""
<div class="main-title">
🎓 Student Performance Prediction System
</div>
<div class="subtitle">
Student Grade Estimation Using Machine Learning
</div>
""", unsafe_allow_html=True)


# ================= PROJECT OVERVIEW =================

st.header("🚀 Project Overview")

st.write(
    "This application analyzes student information "
    "and estimates a possible final grade."
)

a, b, c = st.columns(3)
a.metric("Student Records", "395")
b.metric("ML Algorithms", "2")
c.metric("Input Features", "30")

st.divider()


# ================= MODEL PERFORMANCE =================

st.header("📊 Model Performance")

metrics, importance = get_evaluation()

a, b, c = st.columns(3)
a.metric("Average Prediction Error (MAE)", metrics["MAE"])
b.metric("Root Mean Squared Error (RMSE)", metrics["RMSE"])
c.metric("Model Fit Score (R²)", metrics["R2 Score"])

st.caption(
    "Lower MAE and RMSE indicate smaller prediction errors. "
    "R² is a model-fit measure, not an accuracy percentage."
)


# ================= FEATURE IMPORTANCE =================

st.subheader("🔍 Top 10 Important Features")

if not importance.empty:

    importance = importance.copy()

    importance["Feature"] = (
        importance["Feature"]
        .str.replace("numerical__", "", regex=False)
        .str.replace("categorical__", "", regex=False)
        .str.replace("_", " ", regex=False)
        .str.title()
    )

    feature_names = {
        "Walc": "Weekend Alcohol Use",
        "Dalc": "Weekday Alcohol Use",
        "Absences": "School Absences",
        "Age": "Student Age",
        "Failures": "Past Class Failures",
        "Famrel": "Family Relationship",
        "Freetime": "Free Time",
        "Goout": "Social Activities",
        "Health": "Health",
        "Studytime": "Study Time",
        "Traveltime": "Travel Time"
    }

    importance["Feature"] = importance["Feature"].replace(
        feature_names
    )

    show_static_bar_chart(
        importance.set_index("Feature")["Importance"],
        "Feature Importance",
        "Importance"
    )

else:
    st.info("Feature importance is unavailable.")

st.caption(
    "Feature importance shows how much the model relies on a feature. "
    "It does not establish cause and effect."
)

st.info(
    "Dataset limitation: The data comes from Portuguese schools. "
    "Results may not generalize to students in other countries."
)

st.divider()


# ================= MODEL COMPARISON =================

st.header("⚖️ Model Comparison")

comparison = get_comparison()

st.write(
    "Compare two machine learning algorithms using "
    "the same training and testing split."
)

st.dataframe(
    comparison.rename(columns={
        "Model": "ML Algorithm",
        "MAE": "Average Error",
        "RMSE": "Root Mean Squared Error",
        "R2 Score": "Model Fit Score"
    }),
    use_container_width=True,
    hide_index=True
)

st.subheader("Average Error Comparison")

show_static_bar_chart(
    comparison.set_index("Model")["MAE"],
    "Model Average Error",
    "MAE"
)

st.caption(
    "Lower average error indicates better predictions. "
    "This comparison uses one fixed test split."
)

st.divider()


# ================= CROSS VALIDATION =================

st.header("🔬 Five-Fold Cross-Validation")

cv = get_cv()

st.write(
    "The dataset is divided into five parts. "
    "The models are evaluated across different folds "
    "to compare their average performance."
)

st.dataframe(
    cv.rename(columns={
        "Model": "ML Algorithm",
        "Mean MAE": "Average Error",
        "Mean RMSE": "Root Mean Squared Error",
        "Mean R2": "Average Model Fit Score"
    }),
    use_container_width=True,
    hide_index=True
)

st.subheader("Cross-Validation Error Comparison")

show_static_bar_chart(
    cv.set_index("Model")["Mean MAE"],
    "Cross-Validation Average Error",
    "Mean MAE"
)

st.caption(
    "Lower average error indicates better predictions across the folds."
)

st.divider()


# ================= STUDENT FORM =================

st.header("📝 Student Information")

st.write(
    "Enter the student's information to estimate a final grade."
)

education = {
    0: "No formal education",
    1: "Primary education",
    2: "Middle school",
    3: "Secondary education",
    4: "Higher education"
}

frequency = {
    1: "Very low",
    2: "Low",
    3: "Medium",
    4: "High",
    5: "Very high"
}

schools = {
    "GP": "Gabriel Pereira School",
    "MS": "Mousinho da Silveira School"
}

jobs = {
    "teacher": "Teacher",
    "health": "Healthcare",
    "services": "Services",
    "at_home": "Stays at home",
    "other": "Other"
}


with st.form("student_form"):

    st.subheader("1. Basic Information")

    x, y, z = st.columns(3)

    with x:
        school = choose("School Name", ["GP", "MS"], schools)
        sex = choose("Gender", ["F", "M"], {
            "F": "Female", "M": "Male"
        })
        age = st.number_input("Age", 15, 22, 17)

    with y:
        address = choose("Home Area", ["U", "R"], {
            "U": "Urban area", "R": "Rural area"
        })
        famsize = choose("Family Size", ["GT3", "LE3"], {
            "GT3": "More than 3 people",
            "LE3": "3 or fewer people"
        })
        Pstatus = choose("Parents' Living Situation", ["T", "A"], {
            "T": "Living together",
            "A": "Living separately"
        })

    with z:
        Medu = choose("Mother's Education", list(education), education)
        Fedu = choose("Father's Education", list(education), education)

    st.divider()
    st.subheader("2. Family and School Information")

    x, y = st.columns(2)

    with x:
        Mjob = choose("Mother's Occupation", list(jobs), jobs)
        Fjob = choose("Father's Occupation", list(jobs), jobs)

        reason = choose(
            "Reason for Choosing School",
            ["home", "reputation", "course", "other"],
            {
                "home": "Close to home",
                "reputation": "School reputation",
                "course": "Preferred courses",
                "other": "Other reason"
            }
        )

        guardian = choose(
            "Main Guardian",
            ["mother", "father", "other"],
            {
                "mother": "Mother",
                "father": "Father",
                "other": "Another guardian"
            }
        )

    with y:
        traveltime = choose(
            "Travel Time to School",
            [1, 2, 3, 4],
            {
                1: "Less than 15 minutes",
                2: "15 to 30 minutes",
                3: "30 minutes to 1 hour",
                4: "More than 1 hour"
            }
        )

        studytime = choose(
            "Weekly Study Time",
            [1, 2, 3, 4],
            {
                1: "Less than 2 hours",
                2: "2 to 5 hours",
                3: "5 to 10 hours",
                4: "More than 10 hours"
            }
        )

        failures = choose(
            "Previous Class Failures",
            [0, 1, 2, 3],
            {
                0: "None",
                1: "1",
                2: "2",
                3: "3"
            }
        )

        schoolsup = yes_no("Extra Support from School?")

    st.divider()
    st.subheader("3. Activities and Learning Support")

    x, y, z = st.columns(3)

    with x:
        famsup = yes_no("Family Learning Support?")
        paid = yes_no("Extra Paid Classes?")
        activities = yes_no("Extra Activities?")

    with y:
        nursery = yes_no("Attended Nursery School?")
        higher = yes_no("Plans for Higher Education?")
        internet = yes_no("Internet at Home?")

    with z:
        famrel = choose(
            "Family Relationship Quality",
            [1, 2, 3, 4, 5],
            {
                1: "Very poor",
                2: "Poor",
                3: "Average",
                4: "Good",
                5: "Excellent"
            }
        )

        freetime = choose("Free Time", list(frequency), frequency)
        goout = choose("Going Out with Friends", list(frequency), frequency)

    st.caption(
        "Some research fields use fixed demonstration values "
        "instead of asking for personal disclosures."
    )

    romantic = "no"
    Dalc = 1
    Walc = 1

    st.divider()
    st.subheader("4. Health and Attendance")

    x, y = st.columns(2)

    with x:
        health = choose(
            "Self-Reported Health",
            [1, 2, 3, 4, 5],
            {
                1: "Very poor",
                2: "Poor",
                3: "Average",
                4: "Good",
                5: "Very good"
            }
        )

    with y:
        absences = st.number_input(
            "Number of School Days Missed",
            min_value=0,
            max_value=100,
            value=0
        )

    submit = st.form_submit_button(
        "🚀 Predict Student Performance",
        use_container_width=True
    )


# ================= PREDICTION =================

if submit:

    student_data = {
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences
    }

    try:
        prediction = predict_student_performance(student_data)

        if prediction >= 15:
            category = "Higher Predicted Grade Range"
        elif prediction >= 10:
            category = "Middle Predicted Grade Range"
        else:
            category = "Lower Predicted Grade Range"

        st.divider()
        st.header("🎯 Prediction Result")

        a, b = st.columns(2)

        a.metric(
            "Estimated Final Grade",
            f"{prediction} / 20"
        )

        with b:
            st.subheader(category)
            st.progress(prediction / 20)

        result = pd.DataFrame({
            "Details": [
                "Estimated Final Grade",
                "Maximum Grade",
                "Predicted Grade Range"
            ],
            "Result": [
                prediction,
                20,
                category
            ]
        })

        st.subheader("📋 Result Summary")

        st.dataframe(
            result,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "📥 Download Prediction Report",
            result.to_csv(index=False),
            "student_prediction_report.csv",
            "text/csv",
            use_container_width=True
        )

        st.info(
            "This is a machine learning estimate, not an actual exam "
            "result or guaranteed outcome. It should not be used "
            "to judge a student."
        )

    except Exception as error:
        st.error(f"Prediction error: {error}")


# ================= FOOTER =================

st.divider()

st.markdown("""
<div class="footer">
<h4>🎓 Student Performance Prediction System</h4>
<p>Developed using Python, Scikit-learn and Streamlit</p>
<p>Academic Machine Learning Project | 2026–2027</p>
</div>
""", unsafe_allow_html=True)
