"""
Indian Pharma HR Domain Knowledge Base & Simulated HRIS Profiles
Company: ArogyaLife Pharma Pvt. Ltd. (India)
Units: Hyderabad R&D Centre, Baddi GMP Manufacturing Plant, Pune Formulations Unit,
       Mumbai & Pan-India Field Sales (Medical Representatives & Area Managers).
"""

from typing import Any

COMPANY_NAME = "ArogyaLife Pharma Pvt. Ltd."

# Simulated HRIS employee records for interactive testing in Streamlit
EMPLOYEE_PROFILES: dict[str, dict[str, Any]] = {
    "EMP1042": {
        "emp_id": "EMP1042",
        "name": "Ananya Sharma",
        "role": "Senior Formulation Scientist",
        "department": "R&D - Novel Drug Delivery",
        "segment": "corporate_rd",
        "unit": "Hyderabad Genome Valley R&D",
        "grade": "M2 (Senior Executive)",
        "tenure_years": 5.4,
        "manager": "Dr. Rajesh Kulkarni",
        "ctc_lpa": 18.5,
        "basic_monthly_inr": 61667,
        "city_tier": "Metro",
        "leave_balance": {"PL": 14, "CL": 5, "SL": 7, "CompOff": 2},
        "critical_duty_flag": False,
        "notice_period_days": 60,
    },
    "EMP2089": {
        "emp_id": "EMP2089",
        "name": "Vikram Negi",
        "role": "QA Sterile Compliance Lead",
        "department": "Quality Assurance (USFDA / EU-GMP)",
        "segment": "gmp_plant",
        "unit": "Baddi GMP Manufacturing Unit (HP)",
        "grade": "M3 (Assistant Manager)",
        "tenure_years": 3.2,
        "manager": "Suresh Menon",
        "ctc_lpa": 12.8,
        "basic_monthly_inr": 42667,
        "city_tier": "Non-Metro",
        "leave_balance": {"PL": 9, "CL": 3, "SL": 4, "CompOff": 3},
        "critical_duty_flag": True,  # Upcoming USFDA / EU-GMP sterile batch audit window
        "notice_period_days": 90,
    },
    "EMP3115": {
        "emp_id": "EMP3115",
        "name": "Rohan Deshmukh",
        "role": "Territory Business Manager (Oncology)",
        "department": "Specialty Field Sales",
        "segment": "field_sales",
        "unit": "Mumbai West & Thane HQ",
        "grade": "E2 (Field Executive)",
        "tenure_years": 1.8,
        "manager": "Priya Nair (ZSM)",
        "ctc_lpa": 8.4,
        "basic_monthly_inr": 28000,
        "city_tier": "Metro",
        "leave_balance": {"PL": 6, "CL": 4, "SL": 6, "CompOff": 0},
        "critical_duty_flag": False,
        "notice_period_days": 30,
    },
    "EMP4010": {
        "emp_id": "EMP4010",
        "name": "Meera Iyer",
        "role": "Regulatory Affairs Specialist",
        "department": "CDSCO & Global Filings",
        "segment": "corporate_rd",
        "unit": "Pune Corporate & API Hub",
        "grade": "M2 (Senior Executive)",
        "tenure_years": 6.1,
        "manager": "Kavita Rao",
        "ctc_lpa": 16.0,
        "basic_monthly_inr": 53333,
        "city_tier": "Metro",
        "leave_balance": {"PL": 18, "CL": 6, "SL": 8, "CompOff": 1},
        "critical_duty_flag": False,
        "notice_period_days": 60,
    },
}

# Structured Indian Pharma HR Policy Clauses
HR_POLICIES: dict[str, str] = {
    "leave": """
AROGYALIFE PHARMA LEAVE & ATTENDANCE POLICY (INDIA):
1. Privilege / Earned Leave (PL): 18 days/year (1.5 days accrued monthly). Carry-forward max 45 days; excess above 45 days encashed annually in March payroll on Basic Pay.
   - Auto-approval eligibility: Up to 3 consecutive days (if no critical GMP audit lock).
   - > 3 consecutive days OR during critical GMP/USFDA audit lock requires Manager + HRBP approval.
2. Casual Leave (CL): 7 days/year (non-carry-forward). Max 3 consecutive days at a time; cannot be clubbed with PL except with HRBP exception.
3. Sick Leave (SL): 8 days/year. Medical certificate from a registered practitioner mandatory if > 2 consecutive days.
4. Sandwich Rule: Weekly offs (Sat/Sun or plant rotational off) or public holidays falling between two leave days are counted as leave only for PL/LOP when total absence exceeds 4 days (waived for SL with valid medical certificate).
5. Compensatory Off (Comp-Off): Granted for GMP Plant weekend batch release, stability pull, or QA audit duty; must be availed within 60 days.
6. Maternity Leave (Maternity Benefit Amendment Act, 2017): 26 weeks fully paid for first two surviving children (12 weeks for 3rd+); 12 weeks for commissioning/adopting mothers. Work-from-home option post-leave subject to role feasibility (not applicable to sterile plant floor roles; alternate QA/documentation role offered).
7. Paternity Leave: 7 working days within 3 months of childbirth.
8. Notice Period Leave Rule: During active notice period, PL/CL are generally not permitted; emergency SL requires medical proof and extends notice period day-for-day unless waived by BU Head + HRBP.
""",
    "compensation": """
AROGYALIFE PHARMA COMPENSATION, PAYROLL & STATUTORY BENEFITS (INDIA):
1. CTC Structure:
   - Basic Salary: 40% of Fixed CTC.
   - HRA: 50% of Basic for Metro locations (Mumbai, Hyderabad, Pune, Delhi NCR, Bengaluru); 40% of Basic for Non-Metro / Plant sites (Baddi, Ankleshwar, Sikkim).
   - Leave Travel Allowance (LTA): Up to 1 month Basic/year (tax-exempt on domestic travel twice in a 4-year block under Old Tax Regime).
   - Special Allowance: Balancing component of Fixed CTC.
2. Statutory Deductions & Retirement:
   - EPF (Employees' Provident Fund): 12% of Basic (capped or full Basic per employee election) matched by 12% employer contribution (8.33% EPS up to wage ceiling + balance EPF).
   - Gratuity (Payment of Gratuity Act, 1972): Eligible after completing 5 years (4 yrs 240 days) of continuous service. Formula: (Last drawn Basic * 15 * Completed Years) / 26.
   - Professional Tax (PT) & TDS deducted per state slabs and employee tax regime choice (New vs Old).
3. Pharma-Specific Allowances:
   - Cleanroom / Sterile Grade-A/B Gowning Allowance (GMP Plant): Rs 2,500/month.
   - Night Shift Allowance (Baddi/Pune Plants, 10 PM - 6 AM): Rs 450/shift.
   - Field Sales Daily Allowance (DA): HQ Rs 450/day, Ex-HQ Rs 650/day, Outstation Rs 1,250/day + lodging up to Rs 2,800/night (Metro) / Rs 1,800/night (Non-Metro).
   - Quarterly Sales Incentive: Paid at 100% target achievement (80% threshold qualifier); requires zero UCPMP compliance violations.
4. Salary Advance / Medical Emergency Loan:
   - Up to Rs 25,000 interest-free advance auto-eligible once per financial year (recovered in 3 EMIs).
   - Above Rs 25,000 (max 2 months Basic) requires HRBP + Finance Head approval.
5. Group Mediclaim (GMC): Rs 5 Lakh family floater (Self + Spouse + 2 Kids + Parents/In-laws optional co-pay) + Rs 15 Lakh Group Term Life Insurance.
""",
    "policy": """
AROGYALIFE PHARMA HR POLICIES & COMPLIANCE (INDIA):
1. UCPMP 2024 & Pharma Code of Conduct:
   - Uniform Code for Pharmaceutical Marketing Practices (UCPMP): Strictly prohibits cash gifts, paid foreign travel, or personal hospitality to Healthcare Professionals (HCPs). CME sponsorships require prior Medical Affairs + Compliance approval.
   - Violation leads to zero-tolerance disciplinary action and forfeiture of quarterly incentive.
2. POSH Policy (Sexual Harassment of Women at Workplace Act, 2013):
   - Zero-tolerance across plants, R&D labs, offices, and field visits. Complaints can be filed confidentially with the Internal Committee (IC) within 3 months at posh-ic@arogyalife.in; resolved within 90 days.
3. Separation & Notice Period:
   - Notice Period: 30 days (E1-E2 Field/Junior), 60 days (M1-M2 Corporate/R&D), 90 days (M3+ / Critical GMP QA/QC).
   - Notice Period Buyout / Early Release: Calculated on Basic Pay for shortfall days; requires Manager + HRBP approval (waiver only in genuine medical/compassionate grounds).
4. GMP Plant Dress Code, Bio-Safety & Attendance:
   - Biometric punch mandatory; 3 late arrivals (>15 mins) in a month deducts 0.5 CL.
   - Zero mobile phones inside Grade A/B/C sterile manufacturing zones.
5. Whistleblower & Data Integrity (ALCOA+):
   - Employees reporting GMP data integrity concerns are protected under the Anti-Retaliation Charter.
""",
}


def get_policy_context(category: str, segment: str) -> list[str]:
    """Return relevant Indian Pharma HR policy snippets for parallel retrieval."""
    snippets: list[str] = []
    if category in ("leave", "approval_request"):
        snippets.append(HR_POLICIES["leave"].strip())
    if category in ("compensation", "approval_request"):
        snippets.append(HR_POLICIES["compensation"].strip())
    if category in ("policy", "approval_request") or not snippets:
        snippets.append(HR_POLICIES["policy"].strip())

    if segment == "gmp_plant":
        snippets.append(
            "UNIT ADDENDUM (GMP Plant): Sterile/QA staff have critical audit-window locks; "
            "cleanroom allowance is Rs 2,500/mo, night shift Rs 450/shift, notice period 90 days for M3+."
        )
    elif segment == "field_sales":
        snippets.append(
            "UNIT ADDENDUM (Field Sales): HQ DA Rs 450/day, Ex-HQ Rs 650/day, Outstation Rs 1,250/day. "
            "All HCP engagements must adhere strictly to UCPMP 2024 guidelines."
        )
    elif segment == "corporate_rd":
        snippets.append(
            "UNIT ADDENDUM (R&D / Corporate): Hybrid flexibility (up to 2 WFH days/month with manager nod); "
            "Hyderabad & Pune qualify for 50% Metro HRA."
        )
    return snippets


def format_employee_summary(emp_id: str) -> str:
    """Format an employee HRIS record into clean text for the LLM and UI."""
    emp = EMPLOYEE_PROFILES.get(emp_id, next(iter(EMPLOYEE_PROFILES.values())))
    lb = emp["leave_balance"]
    gratuity_eligible = "Eligible (>5 yrs service)" if emp["tenure_years"] >= 4.8 else f"Not yet eligible ({emp['tenure_years']} yrs; 5 yrs required)"
    return (
        f"Employee: {emp['name']} ({emp['emp_id']}) | Role: {emp['role']} ({emp['grade']})\n"
        f"Unit: {emp['unit']} | Department: {emp['department']} | City Tier: {emp['city_tier']}\n"
        f"Manager: {emp['manager']} | Tenure: {emp['tenure_years']} yrs | Gratuity: {gratuity_eligible}\n"
        f"CTC: Rs {emp['ctc_lpa']} LPA (Monthly Basic: Rs {emp['basic_monthly_inr']:,}) | Notice Period: {emp['notice_period_days']} days\n"
        f"Leave Balances -> PL: {lb['PL']}d, CL: {lb['CL']}d, SL: {lb['SL']}d, Comp-Off: {lb['CompOff']}d\n"
        f"Critical Audit / Shift Lock: {'YES (Active GMP Audit Window)' if emp['critical_duty_flag'] else 'No'}"
    )
