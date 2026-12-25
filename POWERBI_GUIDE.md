# Power BI dashboard: build steps (Power BI Desktop, Windows)

1. Get data > Text/CSV: load `data/processed/daily_sales.csv` and `customer_scores.csv`.
2. In Power Query set `date` to Date, `customer_id` to Text, numbers to Decimal. Close & Apply.
3. New measures:
   - `Total Revenue = SUM(daily_sales[revenue])`
   - `Customers = COUNTROWS(customer_scores)`
   - `High Risk Customers = CALCULATE([Customers], customer_scores[risk_level] = "High")`
   - `Avg Churn Probability = AVERAGE(customer_scores[churn_probability])`
4. Page 1 "Overview": cards (Total Revenue, Customers, High Risk Customers), line chart
   revenue by date, bar chart revenue by country, country slicer.
5. Page 2 "Segments": donut of Customers by segment, bar of sum of monetary by segment,
   matrix segment x risk_level, text box with the action for each segment (see final report).
6. Page 3 "High-Risk Churn": table (customer_id, segment, recency, frequency, monetary,
   churn_probability), visual filter risk_level = High, sort by monetary descending,
   segment slicer.
7. File > Save as `dashboard/retail_churn.pbix` and commit it.

Note: the country slicer affects sales visuals only; the customer table has no country column.
