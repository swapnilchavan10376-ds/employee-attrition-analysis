-- SQLite. Run analysis.py first to populate the employees table in attrition.sqlite.
-- Q01 Employee count
SELECT COUNT(*) AS employees FROM employees;

-- Q02 Department headcount
SELECT Department, COUNT(*) AS employees
FROM employees
GROUP BY Department
ORDER BY employees DESC, Department;

-- Q03 Mean monthly income by department
SELECT Department, ROUND(AVG(MonthlyIncome), 2) AS mean_monthly_income
FROM employees
GROUP BY Department
ORDER BY mean_monthly_income DESC, Department;

-- Q04 Second-highest distinct monthly income
SELECT DISTINCT MonthlyIncome AS second_highest_income
FROM employees
ORDER BY MonthlyIncome DESC
LIMIT 1 OFFSET 1;

-- Q05 Top five employees by income, breaking ties by employee number
SELECT EmployeeNumber, Department, JobRole, MonthlyIncome
FROM employees
ORDER BY MonthlyIncome DESC, EmployeeNumber
LIMIT 5;

-- Q06 Attrition within each department
SELECT Department, COUNT(*) AS employees,
       SUM(CASE WHEN Attrition = 'Yes' THEN 1 ELSE 0 END) AS exits,
       ROUND(100.0 * AVG(CASE WHEN Attrition = 'Yes' THEN 1 ELSE 0 END), 2) AS attrition_pct
FROM employees
GROUP BY Department
ORDER BY attrition_pct DESC, Department;

-- Q07 Employees working overtime
SELECT EmployeeNumber, Department, JobRole, OverTime
FROM employees
WHERE OverTime = 'Yes'
ORDER BY EmployeeNumber;

-- Q08 Average total experience by role
SELECT JobRole, COUNT(*) AS employees, ROUND(AVG(TotalWorkingYears), 2) AS mean_experience_years
FROM employees
GROUP BY JobRole
ORDER BY mean_experience_years DESC, JobRole;

-- Q09 Highest department attrition rate, retaining ties before rounding
WITH rates AS (
    SELECT Department, AVG(CASE WHEN Attrition = 'Yes' THEN 1 ELSE 0 END) AS rate
    FROM employees
    GROUP BY Department
)
SELECT Department, ROUND(100 * rate, 2) AS attrition_pct
FROM rates
WHERE rate = (SELECT MAX(rate) FROM rates)
ORDER BY Department;

-- Q10 Employees with a promotion gap of at least three years
SELECT EmployeeNumber, Department, JobRole, YearsAtCompany, YearsSinceLastPromotion
FROM employees
WHERE YearsSinceLastPromotion >= 3
ORDER BY YearsSinceLastPromotion DESC, EmployeeNumber;
