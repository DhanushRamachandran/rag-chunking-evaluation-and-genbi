"""
Hospital EHR Sample Data Generator
ADSP 34002 — Research Capstone

Generates a realistic synthetic hospital.db (SQLite) with 6 tables:
    patients, admissions, diagnoses, medications, lab_results, physicians

Run: python hospital_ehr.py
Output: data/hospital.db plus one CSV per table in data/csv/

No PHI — all data is fully synthetic.
"""

import sqlite3
import random
from datetime import date, timedelta
from pathlib import Path
import pandas as pd
random.seed(42)

# =============================================================================
# CONFIGURATION
# =============================================================================
N_PHYSICIANS = 30
N_PATIENTS = 200
N_ADMISSIONS = 500
N_DIAGNOSES = 600
N_MEDICATIONS = 700
N_LABS = 900

DATA_DIR = Path(__file__).parent / "data"
DB_PATH = DATA_DIR / "hospital.db"
CSV_DIR = DATA_DIR / "csv"


# =============================================================================
# REFERENCE DATA
# =============================================================================

SPECIALTIES = [
    ("Endocrinology", "Internal Medicine"),
    ("Cardiology", "Cardiovascular"),
    ("Nephrology", "Internal Medicine"),
    ("Oncology", "Oncology"),
    ("Pulmonology", "Internal Medicine"),
    ("Emergency Medicine", "Emergency"),
    ("Surgery", "Surgical"),
    ("Neurology", "Neurosciences"),
    ("Hospitalist", "Internal Medicine"),
    ("Infectious Disease", "Internal Medicine"),
]

FIRST_NAMES = ["James", "Mary", "Robert", "Patricia", "John", "Jennifer", "Michael",
               "Linda", "David", "Barbara", "Sarah", "Emily", "Daniel", "Jessica",
               "Matthew", "Ashley", "Christopher", "Amanda", "Ethan", "Olivia"]

LAST_NAMES = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
              "Davis", "Wilson", "Moore", "Taylor", "Anderson", "Thomas", "Jackson",
              "White", "Harris", "Martin", "Thompson", "Young", "Robinson"]

WARDS = ["ICU", "General", "Surgical", "Cardiac", "Oncology"]
ADMISSION_TYPES = ["Emergency", "Elective", "Transfer"]
INSURANCE_TYPES = ["Medicare", "Medicaid", "Private", "Uninsured"]
GENDERS = ["M", "F", "Other"]

# ICD-10 codes with descriptions (realistic subset)
ICD10_CODES = [
    ("E11.9",  "Type 2 diabetes mellitus without complications"),
    ("E11.65", "Type 2 diabetes mellitus with hyperglycemia"),
    ("N18.3",  "Chronic kidney disease, stage 3 (moderate)"),
    ("N18.4",  "Chronic kidney disease, stage 4 (severe)"),
    ("N18.5",  "Chronic kidney disease, stage 5"),
    ("I10",    "Essential (primary) hypertension"),
    ("I50.9",  "Heart failure, unspecified"),
    ("I25.10", "Atherosclerotic heart disease of native coronary artery"),
    ("J44.1",  "COPD with acute exacerbation"),
    ("C34.10", "Malignant neoplasm of upper lobe, bronchus or lung"),
    ("K70.30", "Alcoholic cirrhosis of liver without ascites"),
    ("A41.9",  "Sepsis, unspecified organism"),
    ("G35",    "Multiple sclerosis"),
    ("M79.3",  "Panniculitis"),
    ("Z87.891","Personal history of nicotine dependence"),
    ("E78.5",  "Hyperlipidemia, unspecified"),
    ("F32.1",  "Major depressive disorder, single episode, moderate"),
    ("B97.29", "Other coronavirus as the cause of diseases"),
]

# Drug names with typical indications
DRUGS = [
    ("metformin",        "500mg",   "twice daily"),
    ("lisinopril",       "10mg",    "once daily"),
    ("atorvastatin",     "40mg",    "once daily at bedtime"),
    ("insulin glargine", "20 units","once daily"),
    ("furosemide",       "40mg",    "twice daily"),
    ("amlodipine",       "5mg",     "once daily"),
    ("omeprazole",       "20mg",    "once daily"),
    ("warfarin",         "5mg",     "once daily"),
    ("aspirin",          "81mg",    "once daily"),
    ("gabapentin",       "300mg",   "three times daily"),
    ("levothyroxine",    "50mcg",   "once daily"),
    ("albuterol",        "2.5mg",   "as needed"),
    ("prednisone",       "10mg",    "once daily"),
    ("carvedilol",       "12.5mg",  "twice daily"),
    ("spironolactone",   "25mg",    "once daily"),
    ("sertraline",       "50mg",    "once daily"),
    ("clopidogrel",      "75mg",    "once daily"),
    ("pantoprazole",     "40mg",    "once daily"),
    ("ondansetron",      "4mg",     "as needed"),
    ("vancomycin",       "1250mg",  "IV every 12 hours"),
]

# Lab tests with realistic reference ranges
LAB_TESTS = [
    ("HbA1c",       (4.0, 12.0),  (4.0, 5.6),    "%"),
    ("eGFR",        (10, 120),    (60, 120),      "mL/min/1.73m²"),
    ("creatinine",  (0.5, 8.0),   (0.6, 1.2),    "mg/dL"),
    ("glucose",     (60, 400),    (70, 100),      "mg/dL"),
    ("hemoglobin",  (6.0, 18.0),  (12.0, 17.5),  "g/dL"),
    ("potassium",   (2.5, 6.5),   (3.5, 5.0),    "mEq/L"),
    ("sodium",      (120, 150),   (135, 145),     "mEq/L"),
    ("BNP",         (10, 5000),   (0, 100),       "pg/mL"),
    ("troponin",    (0.01, 5.0),  (0.0, 0.04),   "ng/mL"),
    ("WBC",         (1.0, 30.0),  (4.5, 11.0),   "10³/μL"),
    ("ALT",         (5, 200),     (7, 56),        "U/L"),
    ("INR",         (0.8, 6.0),   (0.8, 1.2),    "ratio"),
]

DRG_CODES = ["470", "292", "603", "871", "193", "312", "641", "177", "065", "291"]


# =============================================================================
# HELPERS
# =============================================================================

def rand_date(start: date, end: date) -> date:
    delta = (end - start).days
    return start + timedelta(days=random.randint(0, delta))


def rand_name():
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"


# =============================================================================
# GENERATE DATA
# =============================================================================

def generate_physicians(n: int) -> list[dict]:
    rows = []
    for i in range(1, n + 1):
        spec, dept = random.choice(SPECIALTIES)
        rows.append({
            "physician_id": i,
            "name": f"Dr. {rand_name()}",
            "specialty": spec,
            "department": dept,
            "npi": str(random.randint(1000000000, 9999999999)),
        })
    return rows


def generate_patients(n: int, physician_ids: list[int]) -> list[dict]:
    today = date.today()
    rows = []
    for i in range(1, n + 1):
        rows.append({
            "patient_id": i,
            "age": random.randint(18, 92),
            "gender": random.choices(GENDERS, weights=[48, 50, 2])[0],
            "insurance_type": random.choice(INSURANCE_TYPES),
            "primary_care_physician_id": random.choice(physician_ids),
            "zip_code": str(random.randint(10000, 99999)),
            "created_at": rand_date(date(2018, 1, 1), today),
        })
    return rows


def generate_admissions(n: int, patient_ids: list[int], physician_ids: list[int]) -> list[dict]:
    today = date.today()
    rows = []
    for i in range(1, n + 1):
        admit = rand_date(date(2022, 1, 1), today - timedelta(days=1))
        los = random.randint(1, 21)
        discharge = admit + timedelta(days=los)
        if discharge >= today:
            discharge = None  # still admitted
        rows.append({
            "admission_id": i,
            "patient_id": random.choice(patient_ids),
            "admission_date": admit,
            "discharge_date": discharge,
            "ward": random.choice(WARDS),
            "admission_type": random.choices(
                ADMISSION_TYPES, weights=[40, 45, 15]
            )[0],
            "attending_physician_id": random.choice(physician_ids),
            "drg_code": random.choice(DRG_CODES),
        })
    return rows


def generate_diagnoses(n: int, patient_ids: list[int], admission_ids: list[int]) -> list[dict]:
    today = date.today()
    rows = []
    used = set()
    for i in range(1, n + 1):
        pid = random.choice(patient_ids)
        aid = random.choice(admission_ids + [None, None])  # some outpatient
        code, desc = random.choice(ICD10_CODES)
        key = (pid, code)
        primary = 1 if key not in used else 0
        used.add(key)
        rows.append({
            "diagnosis_id": i,
            "patient_id": pid,
            "admission_id": aid,
            "icd10_code": code,
            "description": desc,
            "primary_flag": primary,
            "diagnosed_date": rand_date(date(2020, 1, 1), today),
        })
    return rows


def generate_medications(n: int, patient_ids: list[int], physician_ids: list[int]) -> list[dict]:
    today = date.today()
    rows = []
    for i in range(1, n + 1):
        drug, dose, freq = random.choice(DRUGS)
        start = rand_date(date(2021, 1, 1), today - timedelta(days=30))
        # ~30% of medications are discontinued
        if random.random() < 0.3:
            end = rand_date(start + timedelta(days=7), today)
        else:
            end = None
        rows.append({
            "medication_id": i,
            "patient_id": random.choice(patient_ids),
            "drug_name": drug,
            "dosage": dose,
            "frequency": freq,
            "start_date": start,
            "end_date": end,
            "prescribing_physician_id": random.choice(physician_ids),
        })
    return rows


def generate_labs(n: int, patient_ids: list[int]) -> list[dict]:
    today = date.today()
    rows = []
    for i in range(1, n + 1):
        test, val_range, ref_range, unit = random.choice(LAB_TESTS)
        val = round(random.uniform(*val_range), 2)
        low, high = ref_range
        abnormal = 1 if val < low or val > high else 0
        rows.append({
            "lab_id": i,
            "patient_id": random.choice(patient_ids),
            "test_name": test,
            "result_value": val,
            "unit": unit,
            "reference_range": f"{low}-{high}",
            "abnormal_flag": abnormal,
            "test_date": rand_date(date(2023, 1, 1), today),
        })
    return rows


# =============================================================================
# BUILD DATABASE
# =============================================================================

def create_schema(conn: sqlite3.Connection):
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS physicians (
        physician_id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        specialty TEXT,
        department TEXT,
        npi TEXT UNIQUE
    );

    CREATE TABLE IF NOT EXISTS patients (
        patient_id INTEGER PRIMARY KEY,
        age INTEGER,
        gender TEXT,
        insurance_type TEXT,
        primary_care_physician_id INTEGER REFERENCES physicians(physician_id),
        zip_code TEXT,
        created_at DATE
    );

    CREATE TABLE IF NOT EXISTS admissions (
        admission_id INTEGER PRIMARY KEY,
        patient_id INTEGER REFERENCES patients(patient_id),
        admission_date DATE,
        discharge_date DATE,
        ward TEXT,
        admission_type TEXT,
        attending_physician_id INTEGER REFERENCES physicians(physician_id),
        drg_code TEXT
    );

    CREATE TABLE IF NOT EXISTS diagnoses (
        diagnosis_id INTEGER PRIMARY KEY,
        patient_id INTEGER REFERENCES patients(patient_id),
        admission_id INTEGER REFERENCES admissions(admission_id),
        icd10_code TEXT,
        description TEXT,
        primary_flag INTEGER DEFAULT 0,
        diagnosed_date DATE
    );

    CREATE TABLE IF NOT EXISTS medications (
        medication_id INTEGER PRIMARY KEY,
        patient_id INTEGER REFERENCES patients(patient_id),
        drug_name TEXT,
        dosage TEXT,
        frequency TEXT,
        start_date DATE,
        end_date DATE,
        prescribing_physician_id INTEGER REFERENCES physicians(physician_id)
    );

    CREATE TABLE IF NOT EXISTS lab_results (
        lab_id INTEGER PRIMARY KEY,
        patient_id INTEGER REFERENCES patients(patient_id),
        test_name TEXT,
        result_value REAL,
        unit TEXT,
        reference_range TEXT,
        abnormal_flag INTEGER DEFAULT 0,
        test_date DATE
    );
    """)


def insert_rows(conn: sqlite3.Connection, table: str, rows: list[dict]):
    if not rows:
        return
    cols = list(rows[0].keys())
    placeholders = ", ".join(["?"] * len(cols))
    sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders})"
    conn.executemany(sql, [tuple(str(r[c]) if r[c] is not None else None for c in cols) for r in rows])


def build_db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    create_schema(conn)

    physicians = generate_physicians(N_PHYSICIANS)
    physician_ids = [p["physician_id"] for p in physicians]

    patients = generate_patients(N_PATIENTS, physician_ids)
    patient_ids = [p["patient_id"] for p in patients]

    admissions = generate_admissions(N_ADMISSIONS, patient_ids, physician_ids)
    admission_ids = [a["admission_id"] for a in admissions]

    diagnoses = generate_diagnoses(N_DIAGNOSES, patient_ids, admission_ids)
    medications = generate_medications(N_MEDICATIONS, patient_ids, physician_ids)
    labs = generate_labs(N_LABS, patient_ids)

    insert_rows(conn, "physicians", physicians)
    insert_rows(conn, "patients", patients)
    insert_rows(conn, "admissions", admissions)
    insert_rows(conn, "diagnoses", diagnoses)
    insert_rows(conn, "medications", medications)
    insert_rows(conn, "lab_results", labs)

    conn.commit()
    conn.close()

    print(f"hospital.db created at {DB_PATH}")
    print(f"  physicians:  {N_PHYSICIANS}")
    print(f"  patients:    {N_PATIENTS}")
    print(f"  admissions:  {N_ADMISSIONS}")
    print(f"  diagnoses:   {N_DIAGNOSES}")
    print(f"  medications: {N_MEDICATIONS}")
    print(f"  lab_results: {N_LABS}")

    # Quick sanity check
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    for tbl in ["physicians", "patients", "admissions", "diagnoses", "medications", "lab_results"]:
        cur.execute(f"SELECT COUNT(*) FROM {tbl}")
        count = cur.fetchone()[0]
        print(f"  [{tbl}] {count} rows ✓")
    conn.close()

    conn = sqlite3.connect(DB_PATH)

    dfs = {}
    for tbl in ["physicians", "patients", "admissions", "diagnoses", "medications", "lab_results"]:
        dfs[tbl] = pd.read_sql_query(f"SELECT * FROM {tbl}", conn)
        print(f"  [{tbl}] {len(dfs[tbl])} rows ✓")
        full_path = CSV_DIR / f"{tbl}.csv"
        dfs[tbl].to_csv(full_path)
        print(f"  CSV saved -> {full_path}")

    conn.close()


if __name__ == "__main__":
    build_db()
