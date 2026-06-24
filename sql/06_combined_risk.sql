--ProductCD + card6 together
SELECT
    ProductCD,
    card6,
    
    COUNT(*) AS total_transactions,
    
    SUM(isFraud) AS fraud_count,
    
    ROUND(
        SUM(isFraud) * 100.0 / COUNT(*),
        2
    ) AS fraud_rate_pct

FROM transactions

WHERE card6 IS NOT NULL

GROUP BY ProductCD, card6

HAVING COUNT(*) >= 1000

ORDER BY fraud_rate_pct DESC

LIMIT 10;