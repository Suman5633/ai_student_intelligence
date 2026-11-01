
import streamlit as st
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Student Intelligence",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 AI Student Intelligence Platform")

st.write(
    "Analyze academic performance, identify skill gaps, "
    "explore career paths and assess internship readiness."
)

# ==========================================
# 2. TRAIN ACADEMIC ML MODEL
# ==========================================

@st.cache_resource
def train_academic_model():

    np.random.seed(42)
    n = 1000

    df = pd.DataFrame({
        "study_hours": np.random.randint(1, 10, n),
        "attendance": np.random.randint(50, 101, n),
        "previous_score": np.random.randint(35, 96, n),
        "assignment_score": np.random.randint(40, 101, n),
        "coding_hours": np.random.randint(0, 6, n),
        "sleep_hours": np.random.randint(4, 10, n)
    })

    noise = np.random.normal(0, 5, n)

    df["final_score"] = (
        0.25 * df["study_hours"] * 10
        + 0.20 * df["attendance"]
        + 0.25 * df["previous_score"]
        + 0.20 * df["assignment_score"]
        + 0.10 * df["sleep_hours"] * 10
        + noise
    ).clip(0, 100)

    X = df.drop("final_score", axis=1)
    y = df["final_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    return model, mae, r2


model, model_mae, model_r2 = train_academic_model()

# ==========================================
# 3. CAREER REQUIREMENTS
# ==========================================

career_requirements = {
    "ML Engineer": {
        "Python": 90,
        "Machine Learning": 90,
        "Statistics": 80,
        "SQL": 65,
        "DSA": 70,
        "Git": 70
    },

    "Data Scientist": {
        "Python": 85,
        "Machine Learning": 80,
        "Statistics": 90,
        "SQL": 85,
        "DSA": 50,
        "Git": 60
    },

    "Data Analyst": {
        "Python": 65,
        "Machine Learning": 40,
        "Statistics": 75,
        "SQL": 90,
        "DSA": 30,
        "Git": 50
    },

    "Software Engineer": {
        "Python": 70,
        "Machine Learning": 20,
        "Statistics": 40,
        "SQL": 60,
        "DSA": 95,
        "Git": 85
    },

    "AI Engineer": {
        "Python": 90,
        "Machine Learning": 85,
        "Statistics": 75,
        "SQL": 60,
        "DSA": 70,
        "Git": 75
    }
}

# ==========================================
# 4. INTERNSHIP REQUIREMENTS
# ==========================================

internship_requirements = {
    "Python": 80,
    "Machine Learning": 75,
    "Statistics": 70,
    "SQL": 60,
    "DSA": 65,
    "Git": 65,
    "Projects": 80,
    "Communication": 65,
    "Interview Preparation": 60
}

weights = {
    "Python": 0.15,
    "Machine Learning": 0.20,
    "Statistics": 0.10,
    "SQL": 0.08,
    "DSA": 0.12,
    "Git": 0.08,
    "Projects": 0.15,
    "Communication": 0.06,
    "Interview Preparation": 0.06
}

learning_resources = {
    "Python": "Advanced Python, OOP and problem solving",
    "Machine Learning": "Regression, classification and model evaluation",
    "Statistics": "Probability, distributions and hypothesis testing",
    "SQL": "SQL queries, joins and subqueries",
    "DSA": "Arrays, strings, linked lists and trees",
    "Git": "Git commands, GitHub and version control",
    "Projects": "Build practical end-to-end ML projects",
    "Communication": "Technical presentations and communication",
    "Interview Preparation": "Python and ML interview practice"
}

# ==========================================
# 5. SIDEBAR INPUTS
# ==========================================

st.sidebar.title("Student Profile")

st.sidebar.subheader("Academic Information")

study_hours = st.sidebar.slider(
    "Daily Study Hours", 1, 10, 6
)

attendance = st.sidebar.slider(
    "Attendance (%)", 0, 100, 85
)

previous_score = st.sidebar.slider(
    "Previous Score", 0, 100, 75
)

assignment_score = st.sidebar.slider(
    "Assignment Score", 0, 100, 80
)

coding_hours = st.sidebar.slider(
    "Daily Coding Hours", 0, 10, 3
)

sleep_hours = st.sidebar.slider(
    "Sleep Hours", 1, 12, 7
)

st.sidebar.subheader("Technical Skills")

skill_names = [
    "Python",
    "Machine Learning",
    "Statistics",
    "SQL",
    "DSA",
    "Git",
    "Projects",
    "Communication",
    "Interview Preparation"
]

skills = {}

for skill in skill_names:

    skills[skill] = st.sidebar.slider(
        skill,
        0,
        100,
        50
    )

daily_learning_hours = st.sidebar.slider(
    "Available Learning Hours Per Day",
    1,
    8,
    4
)

# ==========================================
# 6. CREATE DASHBOARD TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Academic Prediction",
    "Skill Analysis",
    "Career Recommendation",
    "Internship Readiness",
    "Learning Roadmap"
])

# ==========================================
# TAB 1: ACADEMIC PREDICTION
# ==========================================

with tab1:

    st.header("📚 Academic Performance Prediction")

    student = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "assignment_score": assignment_score,
        "coding_hours": coding_hours,
        "sleep_hours": sleep_hours
    }])

    prediction = model.predict(student)[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Score",
        f"{prediction:.2f}/100"
    )

    col2.metric(
        "Model MAE",
        f"{model_mae:.2f}"
    )

    col3.metric(
        "Model R2",
        f"{model_r2:.3f}"
    )

    if prediction >= 80:
        st.success("Excellent predicted performance!")

    elif prediction >= 60:
        st.info("Good predicted performance.")

    elif prediction >= 40:
        st.warning("More academic preparation may help.")

    else:
        st.error("Consider additional academic support.")

    st.caption(
        "Experimental model using synthetic data. "
        "This is not a validated real-world academic forecast."
    )

# ==========================================
# TAB 2: SKILL GAP ANALYSIS
# ==========================================

with tab2:

    st.header("📊 Skill Gap Analysis")

    skill_targets = internship_requirements

    skill_data = []

    for skill, required in skill_targets.items():

        current = skills[skill]

        gap = max(0, required - current)

        skill_data.append({
            "Skill": skill,
            "Current": current,
            "Required": required,
            "Gap": gap
        })

    skill_df = pd.DataFrame(skill_data)

    st.dataframe(skill_df, use_container_width=True)

    st.subheader("Visual Skill Analysis")

    st.bar_chart(
        skill_df.set_index("Skill")[["Current", "Required"]]
    )

    weak_skills = skill_df[
        skill_df["Gap"] > 0
    ].sort_values("Gap", ascending=False)

    st.subheader("Skills to Improve")

    for _, row in weak_skills.iterrows():

        st.warning(
            f"{row['Skill']}: Improve by {row['Gap']} points"
        )

# ==========================================
# TAB 3: CAREER RECOMMENDATION
# ==========================================

with tab3:

    st.header("💼 Career Recommendation Engine")

    career_scores = {}

    for career, requirements in career_requirements.items():

        total = 0
        total_weight = 0

        for skill, required in requirements.items():

            current = skills[skill]

            fit = min(current / required, 1)

            total += fit * required
            total_weight += required

        career_scores[career] = round(
            (total / total_weight) * 100, 2
        )

    career_df = pd.DataFrame(
        list(career_scores.items()),
        columns=["Career", "Skill Fit"]
    ).sort_values(
        "Skill Fit",
        ascending=False
    )

    st.dataframe(career_df, use_container_width=True)

    st.bar_chart(
        career_df.set_index("Career")
    )

    top_career = career_df.iloc[0]

    st.success(
        f"Top career match: {top_career['Career']} "
        f"({top_career['Skill Fit']}% skill fit)"
    )

    st.caption(
        "Career scores are heuristic skill-fit estimates, "
        "not job-selection probabilities."
    )

# ==========================================
# TAB 4: INTERNSHIP READINESS
# ==========================================

with tab4:

    st.header("🚀 Internship Readiness Assessment")

    readiness = 0

    for skill, weight in weights.items():

        current = skills[skill]

        required = internship_requirements[skill]

        fit = min(current / required, 1) * 100

        readiness += fit * weight

    col1, col2 = st.columns(2)

    col1.metric(
        "Internship Skill Fit",
        f"{readiness:.2f}%"
    )

    col2.metric(
        "Available Study Hours",
        f"{daily_learning_hours}/day"
    )

    st.progress(int(readiness))

    if readiness >= 80:
        st.success("Strong skill alignment!")

    elif readiness >= 60:
        st.info("Develop your weak areas.")

    elif readiness >= 40:
        st.warning("Focus on technical fundamentals.")

    else:
        st.error("Start with foundational skills.")

    st.caption(
        "This is a weighted skill assessment, not a prediction "
        "of internship selection."
    )

# ==========================================
# TAB 5: LEARNING ROADMAP
# ==========================================

with tab5:

    st.header("📖 Personalized Learning Roadmap")

    roadmap = weak_skills.copy()

    roadmap = roadmap.reset_index(drop=True)

    st.write(
        f"Available learning time: "
        f"{daily_learning_hours} hours per day"
    )

    if len(roadmap) == 0:

        st.success(
            "You have reached all the current skill targets!"
        )

    else:

        for index, row in roadmap.iterrows():

            skill = row["Skill"]

            with st.expander(
                f"Priority {index + 1}: {skill}"
            ):

                st.write(
                    f"Current level: {row['Current']}/100"
                )

                st.write(
                    f"Target level: {row['Required']}/100"
                )

                st.write(
                    f"Skill gap: {row['Gap']} points"
                )

                st.write(
                    "Recommended learning:"
                )

                st.info(
                    learning_resources[skill]
                )

    st.subheader("Download Your Skill Report")

    csv = skill_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Skill Report",
        data=csv,
        file_name="student_skill_report.csv",
        mime="text/csv"
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.write(
    "🎓 AI Student Intelligence Platform"
)

st.caption(
    "Built with Python, Pandas, Scikit-learn and Streamlit. "
    "Educational prototype."
)
