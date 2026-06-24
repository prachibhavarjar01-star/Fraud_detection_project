--top_risky_eamil_domain
SELECT
    P_emaildomain,
    COUNT(*) AS total_transactions,
    SUM(isFraud) AS fraud_count,
    ROUND(
        SUM(isFraud) * 100.0 / COUNT(*),
        2
    ) AS fraud_rate_pct
FROM transactions
WHERE P_emaildomain IS NOT NULL
GROUP BY P_emaildomain
HAVING COUNT(*) >= 1000
ORDER BY fraud_rate_pct DESC
LIMIT 15;

--Is Missing R_emaildomain A Signal?
SELECT
    CASE
        WHEN R_emaildomain IS NULL THEN 'No receiver'
        ELSE 'Has receiver'
    END AS status,
    
    COUNT(*) AS total_transactions,
    
    SUM(isFraud) AS fraud_count,
    
    ROUND(
        SUM(isFraud) * 100.0 / COUNT(*),
        2
    ) AS fraud_rate_pct

FROM transactions

GROUP BY status;

--

