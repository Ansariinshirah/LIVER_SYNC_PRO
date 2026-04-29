import hashlib
import math
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    import joblib
except Exception:
    joblib = None


st.set_page_config(
    page_title="Liver Cirrhosis Detection System",
    page_icon="🫀",
    layout="wide",
)


DB_PATH = "liver_cirrhosis.db"
MODEL_DIR = Path("model")
_thread_local = threading.local()


def get_db_connection():
    if not hasattr(_thread_local, "conn"):
        _thread_local.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _thread_local.conn.row_factory = sqlite3.Row
    return _thread_local.conn


def run_query(query, params=(), fetch=False, fetchone=False):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(query, params)
    conn.commit()
    if fetchone:
        return cursor.fetchone()
    if fetch:
        return cursor.fetchall()
    return None


def timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def init_db():
    run_query(
        """
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT NOT NULL,
            role TEXT NOT NULL,
            full_name TEXT NOT NULL,
            department TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    run_query(
        """
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT UNIQUE NOT NULL,
            full_name TEXT NOT NULL,
            age INTEGER NOT NULL,
            gender TEXT NOT NULL,
            phone TEXT,
            total_bilirubin REAL NOT NULL,
            direct_bilirubin REAL NOT NULL,
            alkaline_phosphatase REAL NOT NULL,
            alt REAL NOT NULL,
            ast REAL NOT NULL,
            total_proteins REAL NOT NULL,
            albumin REAL NOT NULL,
            ag_ratio REAL NOT NULL,
            diagnosis_label TEXT NOT NULL,
            risk_probability REAL NOT NULL,
            created_at TEXT NOT NULL,
            lab_tech_username TEXT NOT NULL,
            hepatologist_note TEXT DEFAULT '',
            medicine_name TEXT DEFAULT '',
            medicine_duration_days INTEGER,
            medicine_frequency_days TEXT DEFAULT '',
            diet_plan TEXT DEFAULT '',
            last_updated_at TEXT DEFAULT ''
        )
        """
    )
    run_query(
        """
        CREATE TABLE IF NOT EXISTS activity_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            actor TEXT NOT NULL,
            role TEXT NOT NULL,
            action TEXT NOT NULL,
            details TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    ensure_patient_columns()


def ensure_patient_columns():
    columns = {
        row["name"] for row in run_query("PRAGMA table_info(patients)", fetch=True)
    }
    if "medicine_duration_days" not in columns:
        run_query("ALTER TABLE patients ADD COLUMN medicine_duration_days INTEGER")
    if "diet_plan" not in columns:
        run_query("ALTER TABLE patients ADD COLUMN diet_plan TEXT DEFAULT ''")


def ensure_demo_users():
    demo_users = [
        ("admin", hash_password("admin123"), "admin", "System Admin", "Administration"),
        ("labtech1", hash_password("lab123"), "lab tech", "Lab Tech Priya", "Laboratory"),
        ("hepato1", hash_password("hep123"), "hepatologist", "Dr. Arjun Rao", "Hepatology"),
    ]
    for username, password, role, full_name, department in demo_users:
        run_query(
            """
            INSERT OR IGNORE INTO users (username, password, role, full_name, department, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (username, password, role, full_name, department, timestamp()),
        )


def set_defaults():
    defaults = {
        "logged_in": False,
        "username": "",
        "role": "",
        "full_name": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def logout():
    for key in ["logged_in", "username", "role", "full_name"]:
        st.session_state[key] = "" if key != "logged_in" else False
    st.rerun()


@st.cache_resource
def load_model_artifacts():
    if joblib is None:
        return None, None

    model_path = MODEL_DIR / "liver_cirrhosis_model.pkl"
    scaler_path = MODEL_DIR / "scaler.pkl"
    if not model_path.exists():
        return None, None

    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path) if scaler_path.exists() else None
        return model, scaler
    except Exception:
        return None, None


def heuristic_probability(features):
    tb = features["total_bilirubin"]
    db = features["direct_bilirubin"]
    ap = features["alkaline_phosphatase"]
    alt = features["alt"]
    ast = features["ast"]
    total_proteins = features["total_proteins"]
    albumin = features["albumin"]
    ag_ratio = features["ag_ratio"]
    age = features["age"]

    score = (
        0.045 * age
        + 0.8 * tb
        + 0.7 * db
        + 0.004 * ap
        + 0.006 * alt
        + 0.006 * ast
        - 0.5 * total_proteins
        - 1.1 * albumin
        - 1.3 * ag_ratio
    )
    probability = 1 / (1 + math.exp(-(score - 5.2)))
    return max(0.01, min(0.99, probability))


def predict_cirrhosis(features):
    model, scaler = load_model_artifacts()
    input_row = [[
        features["total_bilirubin"],
        features["direct_bilirubin"],
        features["alkaline_phosphatase"],
        features["alt"],
        features["ast"],
        features["total_proteins"],
        features["albumin"],
        features["ag_ratio"],
        features["age"],
        1 if features["gender"] == "Male" else 0,
    ]]

    if model is not None:
        try:
            prepared = scaler.transform(input_row) if scaler is not None else input_row
            prediction = int(model.predict(prepared)[0])
            if hasattr(model, "predict_proba"):
                probability = float(model.predict_proba(prepared)[0][1])
            else:
                probability = heuristic_probability(features)
            return prediction, probability
        except Exception:
            pass

    probability = heuristic_probability(features)
    prediction = 1 if probability >= 0.5 else 0
    return prediction, probability


def diagnosis_text(probability):
    if probability >= 0.75:
        return "High Risk of Liver Cirrhosis"
    if probability >= 0.45:
        return "Moderate Risk of Liver Cirrhosis"
    return "Low Risk of Liver Cirrhosis"


def risk_badge(probability):
    if probability >= 0.75:
        return "High", "#b42318", "#fde7e9"
    if probability >= 0.45:
        return "Moderate", "#b54708", "#fff1e6"
    return "Low", "#027a48", "#e8fff3"


def prescription_status(medicine_name, diet_plan, note):
    has_prescription = any(
        value and str(value).strip()
        for value in [medicine_name, diet_plan, note]
    )
    if has_prescription:
        return "Prescribed", "#1d4ed8", "#dbeafe"
    return "Not Prescribed", "#6b7280", "#f3f4f6"


def log_activity(actor, role, action, details):
    run_query(
        """
        INSERT INTO activity_logs (actor, role, action, details, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (actor, role, action, details, timestamp()),
    )


def inject_css():
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top right, rgba(198, 176, 255, 0.28), transparent 28%),
                radial-gradient(circle at left center, rgba(228, 217, 255, 0.55), transparent 24%),
                linear-gradient(180deg, #ffffff 0%, #fcf9ff 100%);
            color: #2f2442;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #fbf7ff 0%, #f2eaff 100%);
            border-right: 1px solid #e8dcff;
        }
        .hero-card, .soft-card, .metric-card {
            background: rgba(255,255,255,0.92);
            border: 1px solid #eadfff;
            border-radius: 22px;
            box-shadow: 0 16px 45px rgba(122, 92, 173, 0.08);
        }
        .hero-card {
            padding: 28px 32px;
            margin-bottom: 20px;
        }
        .soft-card {
            padding: 22px;
            margin-bottom: 18px;
        }
        .metric-card {
            padding: 18px 20px;
            min-height: 120px;
        }
        .lavender-title {
            color: #6d47b1;
            font-weight: 800;
            letter-spacing: 0.2px;
        }
        .subtle-text {
            color: #6c5a88;
            font-size: 0.98rem;
        }
        .pill {
            display: inline-block;
            border-radius: 999px;
            padding: 5px 12px;
            background: #f1e9ff;
            color: #6d47b1;
            border: 1px solid #e0d0ff;
            font-size: 0.85rem;
            font-weight: 700;
        }
        .risk-chip {
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 700;
            display: inline-block;
            margin-top: 8px;
        }
        .status-chip {
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 700;
            display: inline-block;
            margin-top: 8px;
            margin-left: 8px;
        }
        .stButton > button {
            border-radius: 14px;
            border: 1px solid #cbb0ff;
            background: linear-gradient(135deg, #8d68d7 0%, #b58cff 100%);
            color: white;
            font-weight: 700;
        }
        div[data-baseweb="input"] input,
        div[data-baseweb="base-input"] input,
        textarea {
            background: #ffffff !important;
        }
        .dataframe {
            border-radius: 16px;
            overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(title, value, caption):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="subtle-text">{title}</div>
            <div style="font-size: 2rem; font-weight: 800; color: #3f2a66; margin-top: 6px;">{value}</div>
            <div class="subtle-text" style="margin-top: 6px;">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def auth_screen():
    st.markdown(
        """
        <div class="hero-card">
            <div class="pill">AI Assisted Hepatology Workflow</div>
            <h1 class="lavender-title">Liver Cirrhosis Detection and Care System</h1>
            <p class="subtle-text">
                A white and lavender clinical dashboard for admins, lab technicians, and hepatologists.
                Lab staff can register patients and generate instant cirrhosis risk probability. Hepatologists
                can review patient records and add prescriptions, medicine schedules, diet plans, and clinical notes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Login")
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login", use_container_width=True)
        if submitted:
            user = run_query(
                "SELECT * FROM users WHERE username=? AND password=?",
                (username.strip(), hash_password(password)),
                fetchone=True,
            )
            if user:
                st.session_state.logged_in = True
                st.session_state.username = user["username"]
                st.session_state.role = user["role"]
                st.session_state.full_name = user["full_name"]
                log_activity(user["username"], user["role"], "Login", "Successful login")
                st.success(f"Welcome, {user['full_name']}")
                st.rerun()
            else:
                st.error("Invalid username or password.")
        st.info("Demo accounts: admin/admin123, labtech1/lab123, hepato1/hep123")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Register")
        with st.form("register_form", clear_on_submit=True):
            full_name = st.text_input("Full Name")
            username = st.text_input("Create Username")
            password = st.text_input("Create Password", type="password")
            role = st.selectbox("Role", ["admin", "lab tech", "hepatologist"])
            department = st.text_input("Department / Unit", value="General")
            register_submitted = st.form_submit_button("Create Account", use_container_width=True)

        if register_submitted:
            if not full_name.strip() or not username.strip() or not password.strip():
                st.warning("Please fill in all required fields.")
            else:
                existing = run_query(
                    "SELECT username FROM users WHERE username=?",
                    (username.strip(),),
                    fetchone=True,
                )
                if existing:
                    st.error("That username already exists.")
                else:
                    run_query(
                        """
                        INSERT INTO users (username, password, role, full_name, department, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            username.strip(),
                            hash_password(password),
                            role,
                            full_name.strip(),
                            department.strip(),
                            timestamp(),
                        ),
                    )
                    log_activity(username.strip(), role, "Register", "New account created")
                    st.success("Account created successfully. You can log in now.")
        st.markdown("</div>", unsafe_allow_html=True)


def sidebar():
    st.sidebar.markdown(f"### {st.session_state.full_name}")
    st.sidebar.markdown(f"**Username:** `{st.session_state.username}`")
    st.sidebar.markdown(f"**Role:** `{st.session_state.role.title()}`")
    st.sidebar.markdown("---")

    patient_count = run_query("SELECT COUNT(*) AS count FROM patients", fetchone=True)["count"]
    staff_count = run_query("SELECT COUNT(*) AS count FROM users", fetchone=True)["count"]
    high_risk = run_query(
        "SELECT COUNT(*) AS count FROM patients WHERE risk_probability >= 0.75",
        fetchone=True,
    )["count"]

    st.sidebar.metric("Patients", patient_count)
    st.sidebar.metric("Users", staff_count)
    st.sidebar.metric("High Risk", high_risk)

    st.sidebar.markdown("---")
    if st.sidebar.button("Logout", use_container_width=True):
        logout()


def admin_dashboard():
    st.markdown(
        """
        <div class="hero-card">
            <div class="pill">Admin View</div>
            <h2 class="lavender-title">System Monitoring Dashboard</h2>
            <p class="subtle-text">View users, patient activity, and overall cirrhosis risk distribution.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    total_patients = run_query("SELECT COUNT(*) AS count FROM patients", fetchone=True)["count"]
    total_users = run_query("SELECT COUNT(*) AS count FROM users", fetchone=True)["count"]
    avg_risk = run_query("SELECT AVG(risk_probability) AS avg_risk FROM patients", fetchone=True)["avg_risk"]
    today_entries = run_query(
        "SELECT COUNT(*) AS count FROM patients WHERE DATE(created_at)=DATE('now', 'localtime')",
        fetchone=True,
    )["count"]

    with c1:
        render_metric_card("Total Patients", total_patients, "Registered in the system")
    with c2:
        render_metric_card("System Users", total_users, "All active role accounts")
    with c3:
        render_metric_card("Average Risk", f"{(avg_risk or 0) * 100:.1f}%", "Across all patient records")
    with c4:
        render_metric_card("Today Entries", today_entries, "New records added today")

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Patients Overview")
        patients_df = pd.read_sql_query(
            """
            SELECT patient_id, full_name, age, gender, diagnosis_label, risk_probability, created_at, lab_tech_username
            FROM patients
            ORDER BY created_at DESC
            """,
            get_db_connection(),
        )
        if patients_df.empty:
            st.info("No patient records available yet.")
        else:
            styled_df = patients_df.copy()
            styled_df["risk_probability"] = (styled_df["risk_probability"] * 100).round(2).astype(str) + "%"
            st.dataframe(styled_df, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("User Accounts")
        users_df = pd.read_sql_query(
            "SELECT username, full_name, role, department, created_at FROM users ORDER BY created_at DESC",
            get_db_connection(),
        )
        st.dataframe(users_df, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.subheader("Recent Activity")
    activity_df = pd.read_sql_query(
        "SELECT actor, role, action, details, created_at FROM activity_logs ORDER BY id DESC LIMIT 20",
        get_db_connection(),
    )
    if activity_df.empty:
        st.info("No activity logged yet.")
    else:
        st.dataframe(activity_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def lab_dashboard():
    st.markdown(
        """
        <div class="hero-card">
            <div class="pill">Lab Technician</div>
            <h2 class="lavender-title">Patient Registration and AI Screening</h2>
            <p class="subtle-text">Add a patient, generate liver cirrhosis risk probability, and view hepatologist updates.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.05, 0.95])
    with left:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Add Patient Record")
        with st.form("patient_form", clear_on_submit=True):
            name = st.text_input("Patient Name")
            age = st.number_input("Age", min_value=1, max_value=110, value=45)
            gender = st.selectbox("Gender", ["Male", "Female"])
            phone = st.text_input("Phone Number")

            a1, a2 = st.columns(2)
            with a1:
                tb = st.number_input("Total Bilirubin", min_value=0.0, value=1.0, step=0.1)
                db = st.number_input("Direct Bilirubin", min_value=0.0, value=0.5, step=0.1)
                ap = st.number_input("Alkaline Phosphatase", min_value=1.0, value=150.0, step=1.0)
                alt = st.number_input("ALT", min_value=1.0, value=45.0, step=1.0)
            with a2:
                ast = st.number_input("AST", min_value=1.0, value=50.0, step=1.0)
                total_proteins = st.number_input("Total Proteins", min_value=1.0, value=6.8, step=0.1)
                albumin = st.number_input("Albumin", min_value=0.5, value=3.4, step=0.1)
                ag_ratio = st.number_input("A/G Ratio", min_value=0.1, value=0.9, step=0.1)

            submitted = st.form_submit_button("Analyze and Save Patient", use_container_width=True)

        if submitted:
            if not name.strip():
                st.warning("Patient name is required.")
            else:
                patient_id = f"LC{datetime.now().strftime('%Y%m%d%H%M%S')}"
                features = {
                    "total_bilirubin": tb,
                    "direct_bilirubin": db,
                    "alkaline_phosphatase": ap,
                    "alt": alt,
                    "ast": ast,
                    "total_proteins": total_proteins,
                    "albumin": albumin,
                    "ag_ratio": ag_ratio,
                    "age": int(age),
                    "gender": gender,
                }
                prediction, risk_probability = predict_cirrhosis(features)
                diagnosis = diagnosis_text(risk_probability)

                run_query(
                    """
                    INSERT INTO patients (
                        patient_id, full_name, age, gender, phone,
                        total_bilirubin, direct_bilirubin, alkaline_phosphatase, alt, ast,
                        total_proteins, albumin, ag_ratio, diagnosis_label,
                        risk_probability, created_at, lab_tech_username, last_updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        patient_id,
                        name.strip(),
                        int(age),
                        gender,
                        phone.strip(),
                        tb,
                        db,
                        ap,
                        alt,
                        ast,
                        total_proteins,
                        albumin,
                        ag_ratio,
                        diagnosis,
                        risk_probability,
                        timestamp(),
                        st.session_state.username,
                        timestamp(),
                    ),
                )
                log_activity(
                    st.session_state.username,
                    st.session_state.role,
                    "Add Patient",
                    f"{patient_id} added with {risk_probability * 100:.1f}% risk",
                )
                badge_text, text_color, bg_color = risk_badge(risk_probability)
                st.success(f"Patient record saved successfully: {patient_id}")
                st.markdown(
                    f"""
                    <div class="soft-card">
                        <h4 class="lavender-title">AI Diagnosis Result</h4>
                        <p><strong>Diagnosis:</strong> {diagnosis}</p>
                        <p><strong>Risk Probability:</strong> {risk_probability * 100:.2f}%</p>
                        <span class="risk-chip" style="background:{bg_color}; color:{text_color};">{badge_text} Risk</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("My Recent Patients")
        recent_df = pd.read_sql_query(
            """
            SELECT patient_id, full_name, diagnosis_label, risk_probability, created_at
            FROM patients
            WHERE lab_tech_username = ?
            ORDER BY id DESC
            LIMIT 12
            """,
            get_db_connection(),
            params=(st.session_state.username,),
        )
        if recent_df.empty:
            st.info("You have not added any patient records yet.")
        else:
            display_df = recent_df.copy()
            display_df["risk_probability"] = (display_df["risk_probability"] * 100).round(2).astype(str) + "%"
            st.dataframe(display_df, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.subheader("Patient Clinical Updates")
    tech_patients_full = pd.read_sql_query(
        """
        SELECT patient_id, full_name, age, gender, phone, diagnosis_label, risk_probability,
               hepatologist_note, medicine_name, medicine_duration_days, medicine_frequency_days,
               diet_plan, created_at, last_updated_at
        FROM patients
        WHERE lab_tech_username = ?
        ORDER BY id DESC
        """,
        get_db_connection(),
        params=(st.session_state.username,),
    )
    if tech_patients_full.empty:
        st.info("No patient records available yet.")
    else:
        for _, patient in tech_patients_full.iterrows():
            badge_text, text_color, bg_color = risk_badge(patient["risk_probability"])
            status_text, status_text_color, status_bg_color = prescription_status(
                patient["medicine_name"],
                patient["diet_plan"],
                patient["hepatologist_note"],
            )
            with st.expander(
                f"{patient['patient_id']} | {patient['full_name']} | {patient['risk_probability'] * 100:.1f}% risk"
            ):
                a, b, c, d = st.columns(4)
                a.metric("Age", int(patient["age"]))
                b.metric("Gender", patient["gender"])
                c.metric("Phone", patient["phone"] or "N/A")
                d.markdown(
                    f"""
                    <div class='risk-chip' style='background:{bg_color}; color:{text_color};'>{badge_text} Risk</div>
                    <div class='status-chip' style='background:{status_bg_color}; color:{status_text_color};'>{status_text}</div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"""
                    <div class="soft-card">
                        <p><strong>Diagnosis:</strong> {patient['diagnosis_label']}</p>
                        <p><strong>Created At:</strong> {patient['created_at']}</p>
                        <p><strong>Last Updated:</strong> {patient['last_updated_at'] or 'Not updated yet'}</p>
                        <p><strong>Hepatologist Note:</strong> {patient['hepatologist_note'] or 'Not added yet'}</p>
                        <p><strong>Medicine:</strong> {patient['medicine_name'] or 'Not prescribed yet'}</p>
                        <p><strong>Medicine Duration:</strong> {int(patient['medicine_duration_days']) if pd.notna(patient['medicine_duration_days']) else 'Not set'} day(s)</p>
                        <p><strong>Medicine Schedule:</strong> {patient['medicine_frequency_days'] or 'Not set'}</p>
                        <p><strong>Diet Plan:</strong> {patient['diet_plan'] or 'Not added yet'}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.subheader("Delete Patient Record")
    tech_patients = run_query(
        """
        SELECT patient_id, full_name
        FROM patients
        WHERE lab_tech_username = ?
        ORDER BY id DESC
        """,
        (st.session_state.username,),
        fetch=True,
    )
    options = ["Select patient"] + [
        f"{row['patient_id']} - {row['full_name']}" for row in tech_patients
    ]
    selected = st.selectbox("Choose a patient record to delete", options)
    if st.button("Delete Selected Record"):
        if selected == "Select patient":
            st.warning("Please select a patient record first.")
        else:
            patient_id = selected.split(" - ")[0]
            run_query(
                "DELETE FROM patients WHERE patient_id=? AND lab_tech_username=?",
                (patient_id, st.session_state.username),
            )
            log_activity(
                st.session_state.username,
                st.session_state.role,
                "Delete Patient",
                f"{patient_id} removed by lab technician",
            )
            st.success(f"Deleted patient record: {patient_id}")
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def hepatologist_dashboard():
    st.markdown(
        """
        <div class="hero-card">
            <div class="pill">Hepatologist</div>
            <h2 class="lavender-title">Clinical Review and Prescription Desk</h2>
            <p class="subtle-text">Review risk results, update notes, prescribe medicines, and add a patient diet plan.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f1, f2 = st.columns([1, 1])
    with f1:
        patient_search = st.text_input("Search by Patient ID or Name")
    with f2:
        risk_filter = st.selectbox("Filter by Risk", ["All", "High", "Moderate", "Low"])

    query = """
        SELECT *
        FROM patients
        WHERE (
            patient_id LIKE ?
            OR full_name LIKE ?
        )
    """
    params = [f"%{patient_search.strip()}%", f"%{patient_search.strip()}%"]

    if risk_filter == "High":
        query += " AND risk_probability >= 0.75"
    elif risk_filter == "Moderate":
        query += " AND risk_probability >= 0.45 AND risk_probability < 0.75"
    elif risk_filter == "Low":
        query += " AND risk_probability < 0.45"

    query += " ORDER BY risk_probability DESC, id DESC"
    patients = pd.read_sql_query(query, get_db_connection(), params=params)

    if patients.empty:
        st.info("No matching patients found.")
        return

    for _, patient in patients.iterrows():
        badge_text, text_color, bg_color = risk_badge(patient["risk_probability"])
        with st.expander(
            f"{patient['patient_id']} | {patient['full_name']} | {patient['risk_probability'] * 100:.1f}% risk"
        ):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Age", int(patient["age"]))
            c2.metric("Gender", patient["gender"])
            c3.metric("Diagnosis", patient["diagnosis_label"])
            c4.markdown(
                f"<div class='risk-chip' style='background:{bg_color}; color:{text_color};'>{badge_text} Risk</div>",
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="soft-card">
                    <div class="subtle-text">Lab Values</div>
                    <p>
                        Total Bilirubin: <strong>{patient['total_bilirubin']}</strong> |
                        Direct Bilirubin: <strong>{patient['direct_bilirubin']}</strong> |
                        Alkaline Phosphatase: <strong>{patient['alkaline_phosphatase']}</strong><br>
                        ALT: <strong>{patient['alt']}</strong> |
                        AST: <strong>{patient['ast']}</strong> |
                        Albumin: <strong>{patient['albumin']}</strong> |
                        A/G Ratio: <strong>{patient['ag_ratio']}</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            duration_value = int(patient["medicine_duration_days"]) if pd.notna(patient["medicine_duration_days"]) else 7
            with st.form(f"doctor_form_{patient['id']}"):
                note = st.text_area(
                    "Clinical Note",
                    value=patient["hepatologist_note"] or "",
                    height=120,
                )
                pres_col1, pres_col2 = st.columns([0.8, 1.2])
                with pres_col1:
                    duration_days = st.number_input(
                        "Medicine Duration (Days)",
                        min_value=1,
                        max_value=365,
                        value=duration_value,
                        step=1,
                    )
                with pres_col2:
                    medicine_name = st.text_input(
                        "Medicine Prescription",
                        value=patient["medicine_name"] or "",
                    )
                frequency_days = st.text_input(
                    "Frequency / Schedule",
                    value=patient["medicine_frequency_days"] or "",
                    placeholder="Example: 2 times daily after food",
                )
                diet_plan = st.text_area(
                    "Diet Plan",
                    value=patient["diet_plan"] or "",
                    height=120,
                    placeholder="Example: Low sodium diet, avoid alcohol, high protein meals, adequate hydration",
                )
                save = st.form_submit_button("Save Clinical Update", use_container_width=True)

            if save:
                run_query(
                    """
                    UPDATE patients
                    SET hepatologist_note = ?,
                        medicine_name = ?,
                        medicine_duration_days = ?,
                        medicine_frequency_days = ?,
                        diet_plan = ?,
                        last_updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        note.strip(),
                        medicine_name.strip(),
                        int(duration_days),
                        frequency_days.strip(),
                        diet_plan.strip(),
                        timestamp(),
                        int(patient["id"]),
                    ),
                )
                log_activity(
                    st.session_state.username,
                    st.session_state.role,
                    "Clinical Update",
                    f"Updated medicine, duration, diet plan, and note for {patient['patient_id']}",
                )
                st.success(f"Updated record for {patient['patient_id']}")


def main():
    init_db()
    ensure_demo_users()
    set_defaults()
    inject_css()

    if not st.session_state.logged_in:
        auth_screen()
        return

    sidebar()

    if st.session_state.role == "admin":
        admin_dashboard()
    elif st.session_state.role == "lab tech":
        lab_dashboard()
    elif st.session_state.role == "hepatologist":
        hepatologist_dashboard()
    else:
        st.error("Unknown role. Please log in again.")


if __name__ == "__main__":
    main()
