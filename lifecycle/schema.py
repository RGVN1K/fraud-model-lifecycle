"""
What the data should look like, taken from the datasheet of the dataset (question Q7).

Writing this down once has two uses: loading fails loudly when the file is not the one we expect,
and every later step asks this file which columns are categories, numbers or yes/no values.
"""
TARGET = "fraud_bool"
TIME = "month"

CATEGORICAL = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
BINARY = ["email_is_free", "phone_home_valid", "phone_mobile_valid", "has_other_cards", "foreign_request",
          "keep_alive_session"]
NUMERIC = ["income", "name_email_similarity", "prev_address_months_count", "current_address_months_count",
           "customer_age", "days_since_request", "intended_balcon_amount", "zip_count_4w", "velocity_6h",
           "velocity_24h", "velocity_4w", "bank_branch_count_8w", "date_of_birth_distinct_emails_4w",
           "credit_risk_score", "bank_months_count", "proposed_credit_limit", "session_length_in_minutes",
           "device_distinct_emails_8w", "device_fraud_count"]
FEATURES = NUMERIC + BINARY + CATEGORICAL  # 30. "month" is not a feature, see split() in data.py

# The datasheet says "no missing values", but the same page explains that these columns write a
# negative number where the value is unknown. A model would read -1 months as "a very short time".
NEGATIVE_MEANS_MISSING = ["prev_address_months_count", "current_address_months_count", "intended_balcon_amount",
                          "bank_months_count", "session_length_in_minutes", "device_distinct_emails_8w"]

# The datasheet calls this column by a shorter name than the file does.
RENAME = {"device_distinct_emails": "device_distinct_emails_8w"}

DEV_MONTHS = range(0, 6)    # everything we look at, try and choose
TEST_MONTHS = range(6, 8)   # locked: used once, at the very end (the same split as the paper)
