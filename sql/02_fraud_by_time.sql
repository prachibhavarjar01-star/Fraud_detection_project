--Fraud Rate By Hour of Day
SELECT
    FLOOR((TransactionDT % 86400) / 3600) AS hour_of_day,
    COUNT(*) AS total_transactions,
    SUM(isFraud) AS fraud_count,
    ROUND(
        (SUM(isFraud) * 100.0) / COUNT(*),
        2
    ) AS fraud_rate_pct
FROM transactions
GROUP BY hour_of_day
ORDER BY hour_of_day;


--fraud rate by day of week
SELECT
    FLOOR(TransactionDT / 86400) % 7 AS day_of_week,
    COUNT(*) AS total_transactions,
    SUM(isFraud) AS fraud_count,
    ROUND(
        SUM(isFraud) * 100.0 / COUNT(*),
        2
    ) AS fraud_rate_pct
FROM transactions
GROUP BY day_of_week
ORDER BY day_of_week;

--fraud rate over time
SELECT
    FLOOR(TransactionDT / 86400) AS day_number,
    COUNT(*) AS total_transactions,
    SUM(isFraud) AS fraud_count,
    ROUND(
        SUM(isFraud) * 100.0 / COUNT(*),
        2
    ) AS fraud_rate_pct
FROM transactions
GROUP BY day_number
ORDER BY day_number
LIMIT 30;

--
