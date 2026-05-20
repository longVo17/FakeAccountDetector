"""
app_instagram.py — Flask Web App cho Instagram Fake Account Detector
Chay: python app_instagram.py
Truy cap: http://localhost:5001
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify

ROOT      = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'saved_models'

app = Flask(__name__, template_folder=str(ROOT))

model         = joblib.load(MODEL_DIR / 'best_model.pkl')
preprocessor  = joblib.load(MODEL_DIR / 'preprocessor.pkl')
outlier_bounds= joblib.load(MODEL_DIR / 'outlier_bounds.pkl')
FEATURES      = joblib.load(MODEL_DIR / 'feature_list.pkl')

def apply_bounds(X_df, bounds):
    X_c = X_df.copy()
    for col, (lo, hi) in bounds.items():
        if col in X_c.columns:
            X_c[col] = X_c[col].clip(lo, hi)
    return X_c

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        d = request.get_json()

        # Thu thap raw input
        profile_pic      = int(d.get('profile_pic', 0))
        username         = str(d.get('username', '') or '')
        fullname         = str(d.get('fullname', '') or '')
        description      = str(d.get('description', '') or '')
        num_posts        = float(d.get('num_posts', 0) or 0)
        num_followers    = float(d.get('num_followers', 0) or 0)
        num_follows      = float(d.get('num_follows', 0) or 0)
        external_url     = int(d.get('external_url', 0))
        private          = int(d.get('private', 0))

        # Feature engineering
        ulen = len(username)
        udig = sum(c.isdigit() for c in username)
        digit_ratio_username = udig / ulen if ulen > 0 else 0.0

        fname_words = len(fullname.strip().split()) if fullname.strip() else 0

        flen = len(fullname.replace(' ', ''))
        fdig = sum(c.isdigit() for c in fullname)
        digit_ratio_fullname = fdig / flen if flen > 0 else 0.0

        name_eq_username = 1 if username.lower().strip() == fullname.lower().strip() else 0

        desc_length = len(description)

        log1p_num_posts     = float(np.log1p(num_posts))
        log1p_num_followers = float(np.log1p(num_followers))
        log1p_num_follows   = float(np.log1p(num_follows))

        input_dict = {
            'profile_pic':          profile_pic,
            'digit_ratio_username': digit_ratio_username,
            'fullname_words':       fname_words,
            'digit_ratio_fullname': digit_ratio_fullname,
            'name_eq_username':     name_eq_username,
            'description_length':   desc_length,
            'external_url':         external_url,
            'private':              private,
            'log1p_num_posts':      log1p_num_posts,
            'log1p_num_followers':  log1p_num_followers,
            'log1p_num_follows':    log1p_num_follows,
        }

        df_in = pd.DataFrame([input_dict])
        for f in FEATURES:
            if f not in df_in.columns:
                df_in[f] = 0
        df_in = df_in[FEATURES]

        df_capped   = apply_bounds(df_in, outlier_bounds)
        X_processed = preprocessor.transform(df_capped)
        pred        = int(model.predict(X_processed)[0])
        proba       = float(model.predict_proba(X_processed)[0, 1])

        # Risk
        if proba < 0.3:
            risk, risk_color = 'Thap', '#06d6a0'
        elif proba < 0.65:
            risk, risk_color = 'Trung binh', '#ffd166'
        else:
            risk, risk_color = 'Cao', '#ef476f'

        # Signals
        signals = []
        if not profile_pic:
            signals.append({'type': 'warn', 'text': 'Khong co anh dai dien'})
        if digit_ratio_username > 0.3:
            signals.append({'type': 'warn', 'text': f'Username nhieu so ({digit_ratio_username:.0%})'})
        if name_eq_username:
            signals.append({'type': 'warn', 'text': 'Ten == Username (bot pattern!)'})
        if desc_length == 0:
            signals.append({'type': 'warn', 'text': 'Bio trong'})
        if num_posts < 5:
            signals.append({'type': 'warn', 'text': 'Rat it bai dang'})
        if num_followers < 20 and num_follows > 200:
            signals.append({'type': 'warn', 'text': 'Following >> Follower'})
        if not external_url and profile_pic and num_followers > 1000:
            signals.append({'type': 'ok', 'text': 'Co followers nhieu'})
        if external_url:
            signals.append({'type': 'ok', 'text': 'Co website lien ket'})
        if profile_pic:
            signals.append({'type': 'ok', 'text': 'Co anh dai dien'})
        if desc_length > 30:
            signals.append({'type': 'ok', 'text': 'Bio day du'})
        if digit_ratio_fullname > 0.2:
            signals.append({'type': 'warn', 'text': 'Ho ten nhieu so'})
        if fname_words >= 2:
            signals.append({'type': 'ok', 'text': 'Ten day du (>= 2 tu)'})

        return jsonify({
            'success':    True,
            'label':      'FAKE' if pred == 1 else 'REAL',
            'proba_fake': round(proba * 100, 1),
            'proba_real': round((1 - proba) * 100, 1),
            'risk':       risk,
            'risk_color': risk_color,
            'signals':    signals,
            'features':   {
                'digit_ratio_username': round(digit_ratio_username, 3),
                'fullname_words':       fname_words,
                'name_eq_username':     name_eq_username,
                'description_length':  desc_length,
                'log1p_followers':     round(log1p_num_followers, 2),
            }
        })
    except Exception as e:
        import traceback
        return jsonify({'success': False, 'error': str(e), 'trace': traceback.format_exc()}), 500

if __name__ == '__main__':
    print(f"Model loaded: {MODEL_DIR}")
    print(f"Features   : {FEATURES}")
    print("Server     : http://localhost:5001")
    app.run(debug=False, host='0.0.0.0', port=5001)
