import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==============================================================================
# STEP 2: DATA PREPARATION (ETL: EXTRACT, TRANSFORM, LOAD)
# ==============================================================================
# 1. EXTRACT: โหลดข้อมูล CSV (ใส่ r หน้า Path และ keep_default_na=False เพื่อรักษาค่า "None")
file_path = r"D:\Erynta_10395\code\Big-Data-Analytics\data\retail_analytics.csv"
df = pd.read_csv(
    file_path, parse_dates=["TransactionDate"], keep_default_na=False
)

# 2. TRANSFORM: สร้างคอลัมน์วันที่ (Year, Month, Quarter)
df["Year"] = df["TransactionDate"].dt.year
df["Month"] = df["TransactionDate"].dt.month
df["Quarter"] = df["TransactionDate"].dt.quarter.map(
    {1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"}
)

# 3. TRANSFORM: สร้างตัวแปร Flag กลุ่มกำไรต่ำ (Bottom 25th percentile)
profit_q25 = df["Profit"].quantile(0.25)
df["LowProfit"] = (df["Profit"] < profit_q25).astype(int)

# แสดงผลตาราง Step 2
none_count = (df["PromotionType"] == "None").sum()
etl_output = pd.DataFrame({
    "Metric": [
        "Rows loaded",
        "Columns",
        "Missing values",
        "Duplicate rows",
        "Low-profit threshold",
        "New derived columns",
    ],
    "Value": [
        len(df),
        len(df.columns),
        f"{none_count} (in PromotionType - 'None' string, not actual NaN)",
        df.duplicated().sum(),
        f"Profit < ${profit_q25:,.2f} (bottom 25th percentile)",
        "Year, Month, Quarter, LowProfit",
    ],
})
print("=" * 70)
print("STEP 2 — OUTPUT: LOAD AND PREPARE DATA")
print("=" * 70)
print(etl_output.to_string(index=False))
print("\n")


# ==============================================================================
# STEP 3: DESCRIPTIVE ANALYTICS (WHAT HAPPENED?)
# ==============================================================================
print("=" * 70)
print("STEP 3 — DESCRIPTIVE ANALYTICS")
print("=" * 70)

# 3.1 Revenue & Profit by Region
region_stats = (
    df.groupby("Region")
    .agg(
        TotalRevenue=("Revenue", "sum"),
        TotalProfit=("Profit", "sum"),
        AvgMarginPct=("ProfitMarginPct", "mean"),
        Transactions=("TransactionID", "count"),
    )
    .sort_values("TotalRevenue", ascending=False)
)

region_display = region_stats.reset_index().copy()
region_display["TotalRevenue"] = region_display["TotalRevenue"].map(
    "${:,.0f}".format
)
region_display["TotalProfit"] = region_display["TotalProfit"].map(
    "${:,.0f}".format
)
region_display["AvgMarginPct"] = region_display["AvgMarginPct"].map(
    "{:.1f}%".format
)
region_display.columns = [
    "Region",
    "Total Revenue",
    "Total Profit",
    "Avg Margin %",
    "Transactions",
]

print("--- Output: Revenue & Profit by Region ---")
print(region_display.to_string(index=False))
print("\n")

# 3.2 Revenue by Product Category
cat_stats = (
    df.groupby("ProductCategory")
    .agg(
        TotalRevenue=("Revenue", "sum"),
        TotalUnits=("UnitsSold", "sum"),
        AvgPrice=("UnitPrice", "mean"),
    )
    .sort_values("TotalRevenue", ascending=False)
)

cat_display = cat_stats.reset_index().copy()
cat_display["TotalRevenue"] = cat_display["TotalRevenue"].map("${:,.0f}".format)
cat_display["TotalUnits"] = cat_display["TotalUnits"].map("{:,}".format)
cat_display["AvgPrice"] = cat_display["AvgPrice"].map("${:,.2f}".format)
cat_display.columns = [
    "Product Category",
    "Total Revenue",
    "Total Units Sold",
    "Avg Unit Price",
]

print("--- Output: Top Product Categories by Revenue ---")
print(cat_display.to_string(index=False))
print("\n")

# 3.3 Overall Business KPIs
kpi_output = pd.DataFrame({
    "KPI": [
        "Total Transactions",
        "Total Revenue",
        "Total Profit",
        "Average Order Value",
        "Avg Profit Margin",
        "Avg Customer Satisfaction",
        "Top Revenue Category",
        "Top Revenue Region",
    ],
    "Value": [
        len(df),
        f"${df['Revenue'].sum():,.0f}",
        f"${df['Profit'].sum():,.0f}",
        f"${df['Revenue'].mean():,.0f}",
        f"{df['ProfitMarginPct'].mean():.1f}%",
        f"{df['SatisfactionScore'].mean():.2f}/5.0",
        cat_stats.index[0],
        region_stats.index[0],
    ],
})
print("--- Output: Overall Business KPIs ---")
print(kpi_output.to_string(index=False))
print("\n")


# ==============================================================================
# STEP 4: DIAGNOSTIC ANALYTICS (WHY DID IT HAPPEN?)
# ==============================================================================
print("=" * 70)
print("STEP 4 — DIAGNOSTIC ANALYTICS")
print("=" * 70)

# 4.1 Drill-Down: Low-Profit vs Normal-Profit Comparison
lp_stats = (
    df.groupby("LowProfit")[[
        "Revenue",
        "Profit",
        "ProfitMarginPct",
        "DiscountPct",
        "ReturnRate",
        "DaysToShip",
    ]]
    .mean()
    .round(3)
)

lp_display = lp_stats.reset_index().copy()
lp_display["LowProfit"] = lp_display["LowProfit"].map(
    {0: "Normal Profit", 1: "Low Profit"}
)
lp_display["Revenue"] = lp_display["Revenue"].map("${:,.0f}".format)
lp_display["Profit"] = lp_display["Profit"].map("${:,.0f}".format)
lp_display["ProfitMarginPct"] = lp_display["ProfitMarginPct"].map(
    "{:.1f}%".format
)
lp_display["DiscountPct"] = lp_display["DiscountPct"].map("{:.1f}%".format)
lp_display["ReturnRate"] = lp_display["ReturnRate"].map("{:.1f}%".format)
lp_display["DaysToShip"] = lp_display["DaysToShip"].map("{:.1f} days".format)
lp_display.columns = [
    "Group",
    "Avg Revenue",
    "Avg Profit",
    "Profit Margin",
    "Discount %",
    "Return Rate",
    "Days to Ship",
]

print("--- Output: Low-Profit vs Normal-Profit Comparison ---")
print(lp_display.to_string(index=False))
print("\n")

# 4.2 Promotion Type vs Profit (Root Cause)
promo_profit = (
    df.groupby("PromotionType")
    .agg(
        AvgProfit=("Profit", "mean"),
        AvgDiscount=("DiscountPct", "mean"),
        LowProfitRate=("LowProfit", "mean"),
        Count=("TransactionID", "count"),
    )
    .sort_values("AvgProfit", ascending=False)
)

promo_display = promo_profit.reset_index().copy()
promo_display["PromotionType"] = promo_display["PromotionType"].replace(
    {"None": "None (No Promo)"}
)
promo_display["AvgProfit"] = promo_display["AvgProfit"].map("${:,.0f}".format)
promo_display["AvgDiscount"] = promo_display["AvgDiscount"].map(
    "{:.1f}%".format
)
promo_display["LowProfitRate"] = (promo_display["LowProfitRate"] * 100).map(
    "{:.1f}%".format
)
promo_display.columns = [
    "Promotion Type",
    "Avg Profit",
    "Avg Discount",
    "Low-Profit Rate",
    "Count",
]

print("--- Output: Promotion Type Analysis ---")
print(promo_display.to_string(index=False))
print("\n")

# 4.3 Outlier Detection (IQR Method)
Q1, Q3 = df["Revenue"].quantile([0.25, 0.75])
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
outliers = df[(df["Revenue"] < lower) | (df["Revenue"] > upper)]

top_cats = outliers["ProductCategory"].value_counts().head(3)
top_cats_str = ", ".join([f"{k} ({v})" for k, v in top_cats.items()])

outlier_output = pd.DataFrame({
    "Metric": [
        "IQR",
        "Lower fence",
        "Upper fence",
        "Outliers detected",
        "Top outlier categories",
    ],
    "Value": [
        f"${IQR:,.0f} (${Q3:,.0f} - ${Q1:,.0f})",
        f"-${abs(lower):,.0f} (no records below)"
        if lower < 0
        else f"${lower:,.0f}",
        f"${upper:,.0f}",
        (
            f"{len(outliers)} transactions (${outliers['Revenue'].min():,.0f} -"
            f" ${outliers['Revenue'].max():,.0f})"
        ),
        top_cats_str,
    ],
})
print("--- Output: Outlier Detection ---")
print(outlier_output.to_string(index=False))
print("\n")


# ==============================================================================
# STEP 5: VISUALISATION DASHBOARD (8 CHARTS)
# ==============================================================================
fig = plt.figure(figsize=(16, 13))
fig.suptitle(
    "Lab 1 — Descriptive & Diagnostic Analytics\nRetail Analytics Dataset (600"
    " Transactions)",
    fontsize=15,
    fontweight="bold",
    y=0.98,
)

# จัด Layout แบบ 3 แถว (แถว 1 มี 3 กราฟ, แถว 2 มี 2 กราฟ โดยกราฟที่ 4 กว้าง 2 ช่อง, แถว 3 มี 3 กราฟ)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# --- Chart 1: Horizontal bar - Revenue by Region (Descriptive) ---
ax1 = fig.add_subplot(gs[0, 0])
reg_plot = region_stats.sort_values("TotalRevenue", ascending=True)
ax1.barh(
    reg_plot.index, reg_plot["TotalRevenue"], color="#1565C0", height=0.55
)
ax1.set_title("① Descriptive: Total Revenue\nby Region", fontsize=10)
ax1.set_xlabel("Revenue ($)", fontsize=9)
ax1.set_ylabel("Region", fontsize=9)
ax1.tick_params(axis="both", labelsize=8)

# --- Chart 2: Horizontal bar - Top 6 Categories (Descriptive) ---
ax2 = fig.add_subplot(gs[0, 1])
cat_top6 = cat_stats.head(6).sort_values("TotalRevenue", ascending=True)
ax2.barh(
    cat_top6.index, cat_top6["TotalRevenue"], color="#0288D1", height=0.55
)
ax2.set_title(
    "② Descriptive: Revenue by\nProduct Category (Top 6)", fontsize=10
)
ax2.set_xlabel("Revenue ($)", fontsize=9)
ax2.set_ylabel("ProductCategory", fontsize=9)
ax2.tick_params(axis="both", labelsize=8)

# --- Chart 3: Pie chart - Satisfaction distribution (Descriptive) ---
ax3 = fig.add_subplot(gs[0, 2])
sat_map = {
    1: "Very Dissatisfied",
    2: "Dissatisfied",
    3: "Neutral",
    4: "Satisfied",
    5: "Very Satisfied",
}
# กรณีในไฟล์เก็บเป็นตัวเลข 1-5 หรือเป็นข้อความอยู่แล้ว
if pd.api.types.is_numeric_dtype(df["SatisfactionScore"]):
  sat_labels_series = df["SatisfactionScore"].round().map(sat_map)
else:
  sat_labels_series = df["SatisfactionScore"]

order_sat = [
    "Very Satisfied",
    "Satisfied",
    "Dissatisfied",
    "Very Dissatisfied",
    "Neutral",
]
sat_counts = sat_labels_series.value_counts().reindex(order_sat).dropna()
colors_pie = ["#2E7D32", "#66BB6A", "#FDD835", "#EF6C00", "#C62828"]
ax3.pie(
    sat_counts,
    labels=sat_counts.index,
    autopct="%1.0f%%",
    colors=colors_pie,
    textprops={"fontsize": 7.5},
    pctdistance=0.65,
)
ax3.set_title("③ Descriptive: Customer\nSatisfaction Distribution", fontsize=10)

# --- Chart 4: Line chart - Monthly Revenue Trend 2022 vs 2023 (Descriptive) ---
ax4 = fig.add_subplot(gs[1, :2])
monthly_rev = (
    df.groupby(["Year", "Month"])["Revenue"].sum().unstack(level=0)
)
for yr, color in zip(sorted(monthly_rev.columns), ["#1565C0", "#D84315"]):
  ax4.plot(
      monthly_rev.index,
      monthly_rev[yr],
      marker="o",
      linewidth=2,
      label=str(yr),
      color=color,
  )
ax4.set_title(
    "④ Descriptive: Monthly Revenue Trend (2022 vs 2023)", fontsize=10
)
ax4.set_xlabel("Month", fontsize=9)
ax4.set_ylabel("Revenue ($)", fontsize=9)
ax4.legend(fontsize=8)
ax4.grid(True, linestyle="-", alpha=0.25)
ax4.tick_params(axis="both", labelsize=8)

# --- Chart 5: Bar - Avg Profit by Promotion Type (red = worst) (Diagnostic) ---
ax5 = fig.add_subplot(gs[1, 2])
promo_plot = promo_profit.sort_values("AvgProfit", ascending=True)
colors_promo = [
    "#C62828" if idx == "BOGO" else "#2E7D32" for idx in promo_plot.index
]
ax5.barh(
    promo_plot.index, promo_plot["AvgProfit"], color=colors_promo, height=0.55
)
ax5.set_title("⑤ Diagnostic: Avg Profit\nby Promotion Type", fontsize=10)
ax5.set_xlabel("Avg Profit ($)", fontsize=9)
ax5.set_ylabel("PromotionType", fontsize=9)
ax5.tick_params(axis="both", labelsize=8)

# --- Chart 6: Bar - Low-Profit Rate by Customer Segment (Diagnostic) ---
ax6 = fig.add_subplot(gs[2, 0])
seg_lp = (df.groupby("CustomerSegment")["LowProfit"].mean() * 100).sort_values(
    ascending=False
)
ax6.bar(seg_lp.index, seg_lp.values, color="#E65100", width=0.5)
ax6.set_title("⑥ Diagnostic: Low-Profit\nRate by Segment (%)", fontsize=10)
ax6.set_xlabel("CustomerSegment", fontsize=9)
ax6.set_ylabel("Low-Profit Rate (%)", fontsize=9)
ax6.tick_params(axis="x", rotation=35, labelsize=8)
ax6.tick_params(axis="y", labelsize=8)

# --- Chart 7: Scatter - Discount Rate vs Profit (red dots = low profit) (Diagnostic) ---
ax7 = fig.add_subplot(gs[2, 1])
normal_df = df[df["LowProfit"] == 0]
low_df = df[df["LowProfit"] == 1]
# ตรวจสอบสเกล DiscountPct (ถ้าเป็น 0-40 ให้หาร 100 เพื่อให้แกน X เป็น 0.00 - 0.40 ตามรูป)
disc_scale = 100.0 if df["DiscountPct"].max() > 1 else 1.0
ax7.scatter(
    normal_df["DiscountPct"] / disc_scale,
    normal_df["Profit"],
    color="#2E7D32",
    alpha=0.35,
    s=18,
    label="Normal Profit",
)
ax7.scatter(
    low_df["DiscountPct"] / disc_scale,
    low_df["Profit"],
    color="#C62828",
    alpha=0.55,
    s=18,
    label="Low Profit",
)
ax7.set_title(
    "⑦ Diagnostic: Discount Rate\nvs Profit (red=low profit)", fontsize=10
)
ax7.set_xlabel("Discount %", fontsize=9)
ax7.set_ylabel("Profit ($)", fontsize=9)
ax7.tick_params(axis="both", labelsize=8)

# --- Chart 8: Bar - Avg Satisfaction by Channel (Diagnostic) ---
ax8 = fig.add_subplot(gs[2, 2])
chan_sat = df.groupby("Channel")["SatisfactionScore"].mean().sort_values(
    ascending=False
)
ax8.bar(chan_sat.index, chan_sat.values, color="#4A148C", width=0.5)
ax8.set_title("⑧ Diagnostic: Avg Satisfaction\nby Channel", fontsize=10)
ax8.set_xlabel("Channel", fontsize=9)
ax8.set_ylabel("Avg Score (1-5)", fontsize=9)
ax8.set_ylim(0, 5)
ax8.tick_params(axis="x", rotation=35, labelsize=8)
ax8.tick_params(axis="y", labelsize=8)

# บันทึกรูปภาพและแสดงผล
plt.savefig("Lab1_Dashboard.png", dpi=300, bbox_inches="tight")
plt.show()