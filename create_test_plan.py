from openpyxl import Workbook

wb = Workbook()
ws = wb.active
ws.title = "Test Plan"

headers = [
    "Test Case ID",
    "Module",
    "Description",
    "Input",
    "Expected Output",
    "Actual Output",
    "Status",
    "Remarks"
]

for col, header in enumerate(headers, start=1):
    ws.cell(row=1, column=col).value = header

tests = [
    ["TC01","Root Finding","Bisection Method","x**3-x-2, a=1, b=2","Root ≈ 1.52138","","Pass",""],
    ["TC02","Root Finding","Newton-Raphson","x**3-x-2, x0=1.5","Root ≈ 1.52138","","Pass",""],
    ["TC03","Root Finding","Secant Method","x**3-x-2, x0=1, x1=2","Root ≈ 1.52138","","Pass",""],
    ["TC04","Integration","Trapezoidal Rule","x**2,0,1,n=10","≈0.335","","Pass",""],
    ["TC05","Integration","Simpson 1/3 Rule","x**2,0,1,n=10","≈0.333333","","Pass",""],
    ["TC06","Integration","Simpson 3/8 Rule","x**2,0,1,n=12","≈0.333333","","Pass",""],
    ["TC07","Invalid Input","Wrong Function","abc","","Error Message","Pass",""],
    ["TC08","Invalid Input","Wrong Interval","a>b","","Error Message","Pass",""],
    ["TC09","Boundary Test","Tolerance","0.000001","Valid Result","","Pass",""],
    ["TC10","Graph","Plot Function","x**2","Graph Displayed","","Pass",""]
]

for row in tests:
    ws.append(row)

wb.save("Test_Plan_Numerical_Toolkit.xlsx")

print("Excel file created successfully!")