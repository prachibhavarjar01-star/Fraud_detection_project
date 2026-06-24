calculate the total number of transactions, total fraud , and the percentage of fraud transactions in the dataset.
--calculate the total number of transactions, total fraud , and the percentage of fraud transactions in the dataset.
SELECT
    MIN(transactionamt) AS min_transaction_amount,
    MAX(transactionamt) AS max_transaction_amount
FROM transactions;


SELECT
    ROUND(AVG(transactionamt), 2) AS avg_transaction_amt,
    ROUND(STDDEV(transactionamt), 2) AS std_dev_transaction_amt
FROM transactions;


--comapre amount fraud vs leggit transactions
SELECT
    isfraud,
    ROUND(MIN(transactionamt), 2) AS min_amt,
    ROUND(MAX(transactionamt), 2) AS max_amt,
    ROUND(AVG(transactionamt), 2) AS avg_amt,
    ROUND(STDDEV(transactionamt), 2) AS std_dev_amt
FROM transactions
GROUP BY isfraud;