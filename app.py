"""
SCIP - Space Sustainability & Collision Intelligence Platform
Flask API Backend
Author: Radha Sarda, KJSCE
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)  # Allow requests from Lovable frontend

# ── Constants ──────────────────────────────────────────
R_E        = 6371.0
MU         = 3.986e5
SEC_PER_YR = 365.25 * 24 * 3600

# ── Real CelesTrak density table ───────────────────────
# Fetched April 2026 — 13,803 real LEO objects
DENSITY_TABLE = {
    300: 359,  400: 1370, 500: 1850, 600: 2697,
    700: 1500, 800: 210,  900: 420,  1000: 550,
    1100: 380, 1200: 776, 1300: 310, 1400: 250,
    1500: 300
}

def get_object_count(h):
    bins = list(DENSITY_TABLE.keys())
    closest = min(bins, key=lambda b: abs(b - h))
    return DENSITY_TABLE[closest]

def shell_volume(h, dh=50.0):
    r_out = R_E + h + dh
    r_in  = R_E + h - dh
    return (4/3) * np.pi * (r_out**3 - r_in**3)

def v_encounter(h, inc_deg):
    """Inclination-dependent encounter velocity (Kessler 1991)"""
    v_orb = np.sqrt(MU / (R_E + h))
    return v_orb * np.sqrt(1.0 + np.sin(np.radians(inc_deg))**2)

def compute_cei_raw(h, inc, dur_yr, area_m2):
    rho   = get_object_count(h) / shell_volume(h)
    v_rel = v_encounter(h, inc)
    A_km2 = area_m2 * 1e-6
    T_sec = dur_yr * SEC_PER_YR
    return rho * v_rel * A_km2 * T_sec

# ── Normalization anchors ───────────────────────────────
CEI_MIN = compute_cei_raw(300,  0.0,  1,  0.01)
CEI_MAX = compute_cei_raw(600,  97.8, 15, 2.00)

def normalize_cei(cei_raw):
    return float(np.clip((cei_raw - CEI_MIN) / (CEI_MAX - CEI_MIN), 0.0, 1.0))

# ── Train ML classifier on startup ─────────────────────
print("Training ML classifier...")
np.random.seed(42)
N = 5000

h_s   = np.random.uniform(300,  1500, N)
i_s   = np.random.uniform(0,    98,   N)
T_s   = np.random.uniform(1,    15,   N)
m_s   = np.random.uniform(1,    500,  N)
A_s   = np.random.uniform(0.01, 2.0,  N)
P_s   = np.random.randint(0,    2,    N).astype(float)

raw_s  = np.array([compute_cei_raw(h_s[j], i_s[j], T_s[j], A_s[j]) for j in range(N)])
norm_s = np.array([normalize_cei(c) for c in raw_s])

# Percentile-based thresholds
THR_LOW  = np.percentile(norm_s, 33)
THR_HIGH = np.percentile(norm_s, 66)

def label(cn):
    if cn < THR_LOW:  return 0
    if cn < THR_HIGH: return 1
    return 2

RISK_NAMES = {0: "Low", 1: "Medium", 2: "High"}
labels = np.array([label(c) for c in norm_s])
X = np.column_stack([h_s, i_s, norm_s, T_s, m_s, A_s, P_s])
X_tr, X_te, y_tr, y_te = train_test_split(X, labels, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_tr, y_tr)
acc = clf.score(X_te, y_te)
print(f"ML ready | Accuracy: {acc*100:.1f}% | Thresholds: Low<{THR_LOW:.4f} High>={THR_HIGH:.4f}")

# ── SSR Scoring ────────────────────────────────────────
W = dict(disposal=0.30, maneuver=0.25, lifetime=0.20,
         transparency=0.10, collision=0.15)
PENALTY = {"Low": 0.0, "Medium": 0.5, "High": 1.0}

def compute_ssr(disposal, maneuver, lifetime, transparency, collision_input):
    S_m = 1.0 if maneuver else 0.2
    return round(100 * (
        W['disposal']     * disposal     +
        W['maneuver']     * S_m          +
        W['lifetime']     * lifetime     +
        W['transparency'] * transparency +
        W['collision']    * (1 - collision_input)
    ), 1)

def get_tier(score):
    if score >= 70: return "Gold"
    if score >= 50: return "Silver"
    return "Basic"

# ── Routes ─────────────────────────────────────────────
@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "SCIP API running", "version": "1.0"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Extract inputs
        h          = float(data["altitude"])
        inc        = float(data["inclination"])
        dur        = float(data["duration"])
        mass       = float(data["mass"])
        area       = float(data["area"])
        maneuver   = bool(data["maneuver"])
        disposal   = float(data["disposal"])
        transparency = float(data["transparency"])
        lifetime   = float(data["lifetime"])

        # Compute CEI
        cei_raw  = compute_cei_raw(h, inc, dur, area)
        cei_norm = normalize_cei(cei_raw)

        # ML classification
        x = np.array([[h, inc, cei_norm, dur, mass, area, float(maneuver)]])
        risk_int   = clf.predict(x)[0]
        risk_label = RISK_NAMES[risk_int]

        # SSR scores
        ssr_static  = compute_ssr(disposal, maneuver, lifetime, transparency, cei_norm)
        ssr_dynamic = compute_ssr(disposal, maneuver, lifetime, transparency, PENALTY[risk_label])

        return jsonify({
            "cei_norm":    round(cei_norm, 4),
            "cei_raw":     round(float(cei_raw), 6),
            "risk":        risk_label,
            "ssr_static":  ssr_static,
            "ssr_dynamic": ssr_dynamic,
            "static_tier": get_tier(ssr_static),
            "dynamic_tier": get_tier(ssr_dynamic),
            "objects_in_shell": get_object_count(h),
            "ml_accuracy": round(acc * 100, 1),
            "thresholds": {
                "low_max":  round(THR_LOW, 4),
                "high_min": round(THR_HIGH, 4)
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "ml_ready": True})

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
