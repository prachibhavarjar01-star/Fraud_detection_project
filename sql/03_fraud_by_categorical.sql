 --Fraud Rate By Card Network
 SELECT
    card4,
    COUNT(*) AS total_transactions,
    SUM(isFraud) AS fraud_count,
    ROUND(
        SUM(isFraud) * 100.0 / COUNT(*),
        2
    ) AS fraud_rate_pct
FROM transactions
WHERE card4 IS NOT NULL
GROUP BY card4
ORDER BY fraud_rate_pct DESC;


--credit vs debit
SELECT
    card6,
    COUNT(*) AS total_transactions,
    SUM(isFraud) AS fraud_count,
    ROUND(
        SUM(isFraud) * 100.0 / COUNT(*),
        2
    ) AS fraud_rate_pct
FROM transactions
WHERE card6 IS NOT NULL
GROUP BY card6
ORDER BY fraud_rate_pct DESC;

--product code pattern
SELECT
    ProductCD,
    COUNT(*) AS total_transactions,
    SUM(isFraud) AS fraud_count,
    ROUND(
        SUM(isFraud) * 100.0 / COUNT(*),
        2
    ) AS fraud_rate_pct
FROM transactions
GROUP BY ProductCD
ORDER BY fraud_rate_pct DESC;
