# Exploration (development months 0-5 only)

## Fraud rate per month

| month | applications | frauds | fraud_rate | low | high |
|---|---|---|---|---|---|
| 0 | 132440 | 1500 | 0.0113 | 0.0108 | 0.0119 |
| 1 | 127620 | 1198 | 0.0094 | 0.0089 | 0.0099 |
| 2 | 136979 | 1198 | 0.0087 | 0.0083 | 0.0092 |
| 3 | 150936 | 1392 | 0.0092 | 0.0087 | 0.0097 |
| 4 | 127691 | 1452 | 0.0114 | 0.0108 | 0.0120 |
| 5 | 119323 | 1411 | 0.0118 | 0.0112 | 0.0124 |

## Missing values

| column | missing_share | fraud_if_missing | fraud_if_known |
|---|---|---|---|
| intended_balcon_amount | 0.7370 | 0.0122 | 0.0047 |
| prev_address_months_count | 0.7150 | 0.0132 | 0.0028 |
| bank_months_count | 0.2510 | 0.0154 | 0.0085 |
| current_address_months_count | 0.0038 | 0.0030 | 0.0103 |
| session_length_in_minutes | 0.0019 | 0.0086 | 0.0103 |
| device_distinct_emails_8w | 0.0004 | 0.0097 | 0.0103 |

## Each column alone

| column | auc | direction |
|---|---|---|
| housing_status | 0.7196 | category |
| device_os | 0.6877 | category |
| credit_risk_score | 0.6613 | higher = more fraud |
| customer_age | 0.6605 | higher = more fraud |
| proposed_credit_limit | 0.6368 | higher = more fraud |
| current_address_months_count | 0.6339 | higher = more fraud |
| income | 0.6326 | higher = more fraud |
| date_of_birth_distinct_emails_4w | 0.6280 | lower = more fraud |
| keep_alive_session | 0.6183 | lower = more fraud |
| name_email_similarity | 0.6031 | lower = more fraud |
| payment_type | 0.6024 | category |
| bank_branch_count_8w | 0.5883 | lower = more fraud |
| employment_status | 0.5839 | category |
| prev_address_months_count | 0.5804 | higher = more fraud |
| phone_home_valid | 0.5777 | lower = more fraud |
| bank_months_count | 0.5726 | higher = more fraud |
| has_other_cards | 0.5685 | lower = more fraud |
| email_is_free | 0.5650 | higher = more fraud |
| intended_balcon_amount | 0.5402 | higher = more fraud |
| days_since_request | 0.5377 | lower = more fraud |
| velocity_6h | 0.5372 | lower = more fraud |
| device_distinct_emails_8w | 0.5352 | higher = more fraud |
| zip_count_4w | 0.5255 | higher = more fraud |
| phone_mobile_valid | 0.5238 | lower = more fraud |
| velocity_4w | 0.5176 | lower = more fraud |
| velocity_24h | 0.5158 | lower = more fraud |
| foreign_request | 0.5125 | higher = more fraud |
| session_length_in_minutes | 0.5054 | higher = more fraud |
| source | 0.5013 | category |
| device_fraud_count | 0.5000 | constant |

## Change from month 0 to month 5 (PSI)

| column | psi |
|---|---|
| velocity_4w | 6.0812 |
| velocity_24h | 1.8655 |
| velocity_6h | 1.0471 |
| zip_count_4w | 0.7187 |
| date_of_birth_distinct_emails_4w | 0.5136 |
| credit_risk_score | 0.3127 |
| name_email_similarity | 0.2135 |
| payment_type | 0.1830 |
| session_length_in_minutes | 0.1414 |
| prev_address_months_count | 0.1148 |
| current_address_months_count | 0.1085 |
| employment_status | 0.1046 |
| bank_months_count | 0.0896 |
| bank_branch_count_8w | 0.0893 |
| housing_status | 0.0651 |
| has_other_cards | 0.0627 |
| intended_balcon_amount | 0.0473 |
| phone_home_valid | 0.0356 |
| proposed_credit_limit | 0.0347 |
| keep_alive_session | 0.0314 |
| income | 0.0150 |
| device_distinct_emails_8w | 0.0147 |
| device_os | 0.0122 |
| email_is_free | 0.0118 |
| customer_age | 0.0108 |
| foreign_request | 0.0079 |
| phone_mobile_valid | 0.0029 |
| days_since_request | 0.0020 |
| source | 0.0000 |
| device_fraud_count | 0.0000 |
