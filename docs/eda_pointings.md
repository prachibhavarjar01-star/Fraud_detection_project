## Findings--

 - total transaction : 590540
 - fraud_ratee : 3.50%
 - tota_number of fraud transaction : 20,663
 - amount range : $0.25 - $31,937 , mean 135$ , std $239 (right-skewed)
 - fraud avg : $ 149 vs legit avg $135 (slightly higher avg of fraud)
 but fraud max: $5,191 vs legit max: $31,937 (much lower fraud max transaction)

 **Interpertation** Fraudster avoid very large transactions.

-- fraud by time
1- fraud rate by hour of day--  fraud rate hike in bet 4am to 10 am      why -           so what - create time based feature
2-fraud rate by week of day -- constant rate (aorund ~3,00)
3-fraud rate over time(30 days) --  high on month end (date 28 and 30 )

-- fraud by categorical
1-fraud rate by card network--  discover card has more fraud rate - 7.73 , other have around 3.0
2-credit card vs debit caard -- credit card hass more fraud pct = 6.68 ,debit = 2.48
3-product code pattern -- c have highest fraud prcnt -> 11.69

--fraud by email
1 - top risky email domian -- outlook.com- 9.46 > hotmail.com- 5.30 > gmail.com- 4.35
2 - Is Missing R_emaildomain A Signal? --  receiver has mail domian have highrt fraud rate(8.18) than receiver has no mail domain (2.08)


--identity_missingness
1-identity coverage = identity_coverage =24.42  , missing_identiy_coverage =75.58
2-has identity vs no identity fraud rate =  has_identity = 7.85  , no_identity =2.09
3-device rate fraud rate = mobile- 10.17  , desktop = 6.52 , null = 3.13

--comibned risk(ProductCD + card6 together)
1-c has higehr fruad rate  c - credit = 16.92  , c- debit =8.16

