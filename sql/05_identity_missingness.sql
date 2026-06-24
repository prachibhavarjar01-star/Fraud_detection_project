--Identity Coverage
SELECT
    COUNT(*) AS total_transactions,
    COUNT(i.TransactionID) AS has_identity,
    COUNT(*) - COUNT(i.TransactionID) AS no_identity,
    
    ROUND(
        COUNT(i.TransactionID) * 100.0 / COUNT(*),
        2
    ) AS identity_coverage_pct,
    
    ROUND(
        (COUNT(*) - COUNT(i.TransactionID)) * 100.0 / COUNT(*),
        2
    ) AS missing_identity_pct

FROM transactions t
LEFT JOIN identity i
ON t.TransactionID = i.TransactionID;




--has identity vs no identity fraud rate
SELECT
    CASE
        WHEN i.TransactionID IS NULL
        THEN 'No Identity'
        ELSE 'Has Identity'
    END AS group_label,

    COUNT(*) AS total_transactions,

    SUM(t.isFraud) AS fraud_count,

    ROUND(
        AVG(t.isFraud) * 100,
        2
    ) AS fraud_rate_pct

FROM transactions t

LEFT JOIN identity i
ON t.TransactionID = i.TransactionID

GROUP BY group_label;




--device rate fraud rate--
SELECT
    i.DeviceType,

    COUNT(*) AS total_transactions,

    SUM(t.isFraud) AS fraud_count,

    ROUND(
        AVG(t.isFraud) * 100,
        2
    ) AS fraud_rate_pct

FROM transactions t

INNER JOIN identity i
ON t.TransactionID = i.TransactionID

WHERE i.DeviceType IS NOT NULL

GROUP BY i.DeviceType

ORDER BY fraud_rate_pct DESC;
