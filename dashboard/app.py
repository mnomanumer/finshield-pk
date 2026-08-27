import os

import requests
import streamlit as st


API_URL = os.getenv(
    "FINSHIELD_API_URL",
    "http://127.0.0.1:8000",
)


st.set_page_config(
    page_title="FinShield PK",
    page_icon="🛡️",
    layout="wide",
)


st.title("🛡️ FinShield PK")
st.caption("AI-powered transaction fraud detection and risk monitoring")


# ---------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------

def validate_transaction(payload):
    response = requests.post(
        f"{API_URL}/transactions/validate",
        json=payload,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def get_transaction(transaction_id):
    response = requests.get(
        f"{API_URL}/transactions/{transaction_id}",
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def get_transactions(limit=100):
    response = requests.get(
        f"{API_URL}/transactions?limit={limit}",
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


# ---------------------------------------------------------------------
# Sidebar - transaction validation
# ---------------------------------------------------------------------

st.sidebar.header("Transaction Validation")

transaction_id = st.sidebar.text_input(
    "Transaction ID",
    value="DASHBOARD-TEST-001",
)

amount = st.sidebar.number_input(
    "Transaction amount",
    min_value=0.01,
    value=250.0,
    step=10.0,
)

transaction_datetime = st.sidebar.text_input(
    "Transaction datetime",
    value="2018-09-30T21:30:00",
)

customer_tx_count = st.sidebar.number_input(
    "Customer transaction count",
    min_value=0,
    value=8,
    step=1,
)

customer_avg_amount = st.sidebar.number_input(
    "Customer average amount",
    min_value=0.0,
    value=50.0,
    step=5.0,
)

terminal_tx_count = st.sidebar.number_input(
    "Terminal transaction count",
    min_value=0,
    value=20,
    step=1,
)

terminal_avg_amount = st.sidebar.number_input(
    "Terminal average amount",
    min_value=0.0,
    value=55.0,
    step=5.0,
)


if st.sidebar.button(
    "Validate Transaction",
    type="primary",
    use_container_width=True,
):
    payload = {
        "transaction_id": transaction_id,
        "amount": amount,
        "transaction_datetime": transaction_datetime,
        "customer_tx_count": customer_tx_count,
        "customer_avg_amount": customer_avg_amount,
        "terminal_tx_count": terminal_tx_count,
        "terminal_avg_amount": terminal_avg_amount,
    }

    try:
        result = validate_transaction(payload)
        st.session_state["result"] = result
        st.session_state["validation_error"] = None
    except requests.RequestException as exc:
        st.session_state["validation_error"] = str(exc)


validation_error = st.session_state.get("validation_error")

if validation_error:
    st.error(f"API request failed: {validation_error}")


# ---------------------------------------------------------------------
# Validation result
# ---------------------------------------------------------------------

result = st.session_state.get("result")


if result:
    st.divider()
    st.header("Transaction Risk Assessment")

    risk_level = result.get("risk_level", "UNKNOWN")
    decision = result.get("decision", "UNKNOWN")
    probability = float(result.get("fraud_probability", 0.0))

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Fraud Probability",
            f"{probability:.2%}",
        )

    with col2:
        st.metric(
            "Risk Level",
            risk_level,
        )

    with col3:
        st.metric(
            "Decision",
            decision,
        )

    st.progress(
        min(max(probability, 0.0), 1.0),
        text=f"Fraud probability: {probability:.2%}",
    )

    st.subheader("Transaction Details")

    transaction_col1, transaction_col2, transaction_col3 = st.columns(3)

    with transaction_col1:
        st.write(
            f"**Transaction ID:** "
            f"{result.get('transaction_id', transaction_id)}"
        )

    with transaction_col2:
        st.write(
            f"**Amount:** "
            f"${result.get('transaction_amount', amount):,.2f}"
        )

    with transaction_col3:
        st.write(
            f"**Datetime:** "
            f"{result.get('transaction_datetime', transaction_datetime)}"
        )

    st.subheader("Risk Analysis")

    increasing = result.get(
        "risk_increasing_factors",
        [],
    )

    reducing = result.get(
        "risk_reducing_factors",
        [],
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Risk Increasing Factors")

        if increasing:
            for factor in increasing:
                st.error(factor)
        else:
            st.success(
                "No significant risk-increasing factors."
            )

    with col2:
        st.markdown("### Risk Reducing Factors")

        if reducing:
            for factor in reducing:
                st.success(factor)
        else:
            st.info(
                "No significant risk-reducing factors."
            )

    explanations = result.get(
        "explanations",
        [],
    )

    if explanations:
        st.subheader("Model Explanation")

        explanation_rows = []

        for item in explanations:
            explanation_rows.append(
                {
                    "Feature": item.get("feature"),
                    "Value": item.get("value"),
                    "SHAP Value": item.get("shap_value"),
                    "Direction": item.get("direction"),
                    "Explanation": item.get("explanation"),
                }
            )

        st.dataframe(
            explanation_rows,
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------
# Transaction monitoring
# ---------------------------------------------------------------------

st.divider()
st.header("Transaction Monitoring")

try:
    transactions = get_transactions(limit=100)

    if transactions:
        total_transactions = len(transactions)

        high_risk_transactions = sum(
            1
            for transaction in transactions
            if transaction.get("risk_level") == "HIGH"
        )

        blocked_transactions = sum(
            1
            for transaction in transactions
            if transaction.get("decision") == "BLOCK"
        )

        average_probability = (
            sum(
                float(
                    transaction.get(
                        "fraud_probability",
                        0.0,
                    )
                )
                for transaction in transactions
            )
            / total_transactions
        )

        metric1, metric2, metric3, metric4 = st.columns(4)

        with metric1:
            st.metric(
                "Transactions",
                total_transactions,
            )

        with metric2:
            st.metric(
                "High Risk",
                high_risk_transactions,
            )

        with metric3:
            st.metric(
                "Blocked",
                blocked_transactions,
            )

        with metric4:
            st.metric(
                "Avg Fraud Probability",
                f"{average_probability:.2%}",
            )

        st.subheader("Recent Transactions")

        history_rows = []

        for transaction in transactions:
            history_rows.append(
                {
                    "Transaction ID": transaction.get(
                        "transaction_id"
                    ),
                    "Amount": transaction.get(
                        "amount"
                    ),
                    "Fraud Probability": (
                        float(
                            transaction.get(
                                "fraud_probability",
                                0.0,
                            )
                        )
                    ),
                    "Risk Level": transaction.get(
                        "risk_level"
                    ),
                    "Decision": transaction.get(
                        "decision"
                    ),
                    "Datetime": transaction.get(
                        "transaction_datetime"
                    ),
                }
            )

        st.dataframe(
            history_rows,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Amount": st.column_config.NumberColumn(
                    "Amount",
                    format="$%.2f",
                ),
                "Fraud Probability": st.column_config.ProgressColumn(
                    "Fraud Probability",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
            },
        )

    else:
        st.info("No transactions have been recorded yet.")

except requests.RequestException as exc:
    st.warning(
        f"Transaction monitoring unavailable: {exc}"
    )


# ---------------------------------------------------------------------
# Transaction lookup
# ---------------------------------------------------------------------

st.divider()
st.header("Transaction Lookup")

lookup_id = st.text_input(
    "Transaction ID",
    value="DOCKER-TEST-002",
)

if st.button(
    "Lookup Transaction",
    use_container_width=False,
):
    try:
        transaction = get_transaction(lookup_id)
        st.json(transaction)

    except requests.HTTPError as exc:
        if (
            exc.response is not None
            and exc.response.status_code == 404
        ):
            st.warning("Transaction not found.")
        else:
            st.error(
                f"API request failed: {exc}"
            )

    except requests.RequestException as exc:
        st.error(
            f"API request failed: {exc}"
        )
