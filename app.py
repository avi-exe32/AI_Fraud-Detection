from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import json
import numpy as np
import pandas as pd
from math import radians, sin, cos, sqrt, atan2
from datetime import datetime

app = Flask(__name__)
CORS(app)  # allows the HTML page to talk to this server

# ─── Load model & metadata ───────────────────────────────
with open('fraud_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('model_meta.json', 'r') as f:
    meta = json.load(f)

FEATURES = meta['features']
cat_fraud_rate = meta['category_fraud_rate']

# ─── Store last transaction per card (for Impossible Traveler) ───
last_transaction = {}
card_session = {}

# ─── Haversine distance ──────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1-a))

# ─── Main scoring endpoint ───────────────────────────────
@app.route('/score', methods=['POST'])
def score():
    data = request.json
    cc_num     = data['cc_num']
    amt        = float(data['amt'])
    category   = data['category']
    merch_lat  = float(data['merch_lat'])
    merch_long = float(data['merch_long'])
    user_lat   = float(data['user_lat'])
    user_long  = float(data['user_long'])
    unix_time  = float(data['unix_time'])

    now = datetime.fromtimestamp(unix_time)

    # ── Impossible Traveler ──────────────────────────
    prev = last_transaction.get(cc_num)
    if prev:
        consec_dist  = haversine(prev['merch_lat'], prev['merch_long'], merch_lat, merch_long)
        time_gap     = max((unix_time - prev['unix_time']) / 3600, 0.0001)
        travel_speed = consec_dist / time_gap
    else:
        consec_dist  = 0
        time_gap     = 24
        travel_speed = 0

    is_impossible = int(travel_speed > 500)
    is_fast       = int(travel_speed > 200)

    # ── Distance home to merchant ────────────────────
    dist_home = haversine(user_lat, user_long, merch_lat, merch_long)

    # ── Time features ────────────────────────────────
    hour       = now.hour
    dow        = now.weekday()
    month      = now.month
    is_night   = int(hour >= 22 or hour <= 5)
    is_weekend = int(dow >= 5)

    # ── VELOCITY — tracked server-side per card ──────
    session = card_session.get(cc_num, {
        'tx_times': [],
        'tx_amounts': [],
    })

    # Add current transaction time
    session['tx_times'].append(unix_time)
    session['tx_amounts'].append(amt)

    # Count transactions in last 1 hour and 24 hours
    one_hour_ago  = unix_time - 3600
    one_day_ago   = unix_time - 86400
    tx_count_1h   = sum(1 for t in session['tx_times'] if t >= one_hour_ago)
    tx_count_1d   = sum(1 for t in session['tx_times'] if t >= one_day_ago)

    # Amount change ratio vs previous transaction
    if len(session['tx_amounts']) > 1:
        prev_amt       = session['tx_amounts'][-2]
        amt_change     = amt / max(prev_amt, 1)
    else:
        amt_change     = 1.0

    # Save updated session
    card_session[cc_num] = session

    # ── Behavioral Profile ───────────────────────────
    card_avg   = float(data.get('card_avg_amt', amt))
    card_std   = float(data.get('card_std_amt', 1))

    # Recalculate from actual session history if enough data
    if len(session['tx_amounts']) >= 3:
        card_avg = float(np.mean(session['tx_amounts']))
        card_std = float(np.std(session['tx_amounts'])) or 1.0

    amt_zscore = (amt - card_avg) / max(card_std, 1)
    is_anomaly = int(amt_zscore > 3)

    # ── Category fraud rate ──────────────────────────
    cat_rate = cat_fraud_rate.get(category, 0.005)

    # ── Encode categoricals ──────────────────────────
    gender_enc   = 0 if data.get('gender', 'M') == 'F' else 1
    state_enc    = hash(data.get('state', 'CA')) % 50
    category_enc = hash(category) % 14

    # ── Build feature vector ─────────────────────────
    features = {
        'amt':                    amt,
        'hour':                   hour,
        'day_of_week':            dow,
        'month':                  month,
        'is_night':               is_night,
        'is_weekend':             is_weekend,
        'age':                    int(data.get('age', 35)),
        'gender_enc':             gender_enc,
        'city_pop':               int(data.get('city_pop', 50000)),
        'dist_home_to_merchant':  dist_home,
        'consec_dist_km':         consec_dist,
        'time_gap_hours':         time_gap,
        'travel_speed_kmh':       travel_speed,
        'is_impossible_traveler': is_impossible,
        'is_fast_traveler':       is_fast,
        'tx_count_1h':            tx_count_1h,
        'tx_count_1d':            tx_count_1d,
        'amt_change_ratio':       amt_change,
        'amt_zscore':             amt_zscore,
        'card_avg_amt':           card_avg,
        'card_std_amt':           card_std,
        'is_amt_anomaly':         is_anomaly,
        'category_fraud_rate':    cat_rate,
        'state_enc':              state_enc,
        'category_enc':           category_enc,
    }

    X = pd.DataFrame([features])[FEATURES]
    fraud_prob = model.predict_proba(X)[0][1]
    is_fraud   = bool(fraud_prob >= 0.5)

    # ── Save for next Impossible Traveler check ──────
    last_transaction[cc_num] = {
        'merch_lat':  merch_lat,
        'merch_long': merch_long,
        'unix_time':  unix_time,
        'amt':        amt,
    }

    # ── Build flags ──────────────────────────────────
    flags = []
    if is_impossible:    flags.append("🚨 Impossible Traveler Detected!")
    if is_fast:          flags.append("⚡ Suspicious Travel Speed")
    if is_anomaly:       flags.append("💸 Unusual Spend Amount")
    if tx_count_1h >= 3: flags.append(f"🔁 High Velocity: {tx_count_1h} transactions in 1 hour")
    if tx_count_1h >= 5: flags.append(f"🔥 Extreme Velocity: {tx_count_1h} tx in 60 mins!")
    if amt_change > 5:   flags.append(f"📈 Amount spike: {amt_change:.1f}x previous transaction")

    return jsonify({
        'fraud_probability': round(float(fraud_prob) * 100, 2),
        'is_fraud':          is_fraud,
        'flags':             flags,
        'details': {
            'travel_speed_kmh':       round(travel_speed, 1),
            'consec_dist_km':         round(consec_dist, 1),
            'time_gap_hours':         round(time_gap, 2),
            'amt_zscore':             round(amt_zscore, 2),
            'dist_home_to_merchant':  round(dist_home, 1),
            'tx_count_1h':            tx_count_1h,
            'tx_count_1d':            tx_count_1d,
        }
    })


@app.route('/reset', methods=['POST'])
def reset():
    last_transaction.clear()
    card_session.clear()  # ← add this line
    return jsonify({'status': 'reset done'})

@app.route('/ping', methods=['GET'])
def ping():
    return jsonify({'status': 'online'})

if __name__ == '__main__':
    print("🚀 Fraud Detection API running at http://localhost:5000")
    app.run(debug=True, port=5000)