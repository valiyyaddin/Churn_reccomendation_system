import streamlit as st
import requests

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="SmartShop AI", page_icon="🛒", layout="wide")
st.title("🛒 SmartShop AI — Customer Retention Platform")

# ── Sidebar: Train model ─────────────────────────────────────
st.sidebar.header("⚙️ Model Management")
if st.sidebar.button("Train / Re-train Model"):
    with st.spinner("Training..."):
        try:
            r = requests.post(f"{API_BASE}/train", timeout=120)
            r.raise_for_status()
            data = r.json()
            st.sidebar.success(f"ROC-AUC: {data['roc_auc']:.4f} | F1: {data['f1']:.4f}")
        except requests.exceptions.ConnectionError:
            st.sidebar.error("Cannot connect to API. Start the backend first.")
        except Exception as e:
            st.sidebar.error(str(e))

# ── Tab layout ────────────────────────────────────────────────
tab_predict, tab_products, tab_events = st.tabs(
    ["🔮 Churn Prediction", "📦 Product Catalog", "📊 Log Event"]
)

# ── Tab 1: Churn Prediction + Recommendations ────────────────
with tab_predict:
    st.subheader("Predict Churn & Get Recommendations")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 18, 100, 35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        tenure = st.number_input("Tenure (months)", 0, 100, 12)
        usage_freq = st.number_input("Usage Frequency", 0, 50, 10)
        support_calls = st.number_input("Support Calls", 0, 20, 3)

    with col2:
        payment_delay = st.number_input("Payment Delay (days)", 0, 60, 10)
        sub_type = st.selectbox("Subscription Type", ["Basic", "Standard", "Premium"])
        contract = st.selectbox("Contract Length", ["Monthly", "Quarterly", "Annual"])
        total_spend = st.number_input("Total Spend", 0.0, 5000.0, 500.0)
        last_interaction = st.number_input("Last Interaction (days)", 0, 60, 10)

    if st.button("Predict Churn", type="primary"):
        payload = {
            "age": age, "gender": gender, "tenure": tenure,
            "usage_frequency": usage_freq, "support_calls": support_calls,
            "payment_delay": payment_delay, "subscription_type": sub_type,
            "contract_length": contract, "total_spend": total_spend,
            "last_interaction": last_interaction,
        }
        try:
            # Predict
            r = requests.post(f"{API_BASE}/predict-churn", json=payload, timeout=30)
            r.raise_for_status()
            pred = r.json()

            prob = pred["churn_probability"]
            label = "🔴 Will Churn" if pred["churn_prediction"] else "🟢 Will Stay"
            st.metric("Churn Probability", f"{prob:.2%}", label)

            # Recommend
            rec_payload = {
                "churn_probability": prob,
                "support_calls": support_calls,
                "payment_delay": payment_delay,
                "last_interaction": last_interaction,
            }
            r2 = requests.post(f"{API_BASE}/recommend", json=rec_payload, timeout=30)
            r2.raise_for_status()
            rec = r2.json()

            risk_colors = {"high": "🔴", "medium": "🟡", "low": "🟢"}
            st.subheader(f"{risk_colors.get(rec['risk_level'], '')} Risk Level: {rec['risk_level'].upper()}")

            st.write("**Retention Strategies:**")
            for s in rec["strategies"]:
                st.write(f"- **{s['action']}**: {s['detail']}")

            if rec["context_tips"]:
                st.write("**Context Tips:**")
                for tip in rec["context_tips"]:
                    st.info(tip)

            if rec.get("recommended_products"):
                st.write("**Recommended Products:**")
                for p in rec["recommended_products"]:
                    st.write(f"- {p['name']} ({p['category']}) — ${p['price']:.2f}")

        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to API. Is the backend running?")
        except Exception as e:
            st.error(str(e))

# ── Tab 2: Products ──────────────────────────────────────────
with tab_products:
    st.subheader("Product Catalog")
    if st.button("Load Products"):
        try:
            r = requests.get(f"{API_BASE}/products", timeout=10)
            r.raise_for_status()
            products = r.json()
            if products:
                st.table(products)
            else:
                st.info("No products found. Run the seed script first.")
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to API.")

# ── Tab 3: Log Event ─────────────────────────────────────────
with tab_events:
    st.subheader("Log User Interaction")
    user_id = st.number_input("User ID", 1, 10000, 1)
    product_id = st.number_input("Product ID", 1, 10000, 1)
    event_type = st.selectbox("Event Type", ["view", "click", "purchase"])

    if st.button("Log Event"):
        try:
            r = requests.post(
                f"{API_BASE}/event",
                json={"user_id": user_id, "product_id": product_id, "event_type": event_type},
                timeout=10,
            )
            r.raise_for_status()
            st.success(f"Event logged: {r.json()}")
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to API.")
        except Exception as e:
            st.error(str(e))
