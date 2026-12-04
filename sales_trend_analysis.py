import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style='whitegrid', palette='muted')
pd.set_option("display.float_format",lambda x: '%.2f' % x)

print("=== UNDERSTAND THE BUSINESS QUESTION===")
print("\n=== CREATE OR LOAD A DATA===")

rng=np.random.default_rng(42)
n=2000
orders=pd.DataFrame({
    "order_date": pd.to_datetime("2025-01-01")+ pd.to_timedelta(rng.integers(0,365,n),unit="D"),
    "customer_id": rng.integers(1,301,n),
    "category":rng.choice(['Electronics','Fashion','Home','Books'],n,p=[0.3,0.35,0.2,0.15]),
    "amount":rng.gamma(2.0,600,n).round(2),
    })

print(f"Data Shape:{orders.shape}")
print("Missing values:",orders.isna().sum().sum())
print("Duplicate Rows:",orders.duplicated().sum())

print("\n=== ADD DATE FEATURES ===")
orders['month']=orders['order_date'].dt.to_period("M")
orders['weekday']=orders['order_date'].dt.day_name()
orders['quarter']=orders['order_date'].dt.quarter

print("\n=== ANALYSE THE TREND ===")
monthly=orders.groupby('month')['amount'].sum()
monthly_growth= (monthly.pct_change()*100).round(1)

print("Monthly Revenue:")
print(monthly.round(0))
print("\nMonth-over-Month Groeth (%):")
print(monthly_growth)

best_month=monthly.idxmax()
worst_month=monthly.idxmin()
print(f"\nBest Month:{best_month} (${monthly.max():,.2f})")
print(f"\nWorst Month:{worst_month} (${monthly.min():,.2f})")

print("\n=== COMPARE CATEGORIES ===")
by_category=orders.groupby("category")['amount'].agg(['sum','mean','count']).sort_values("sum",ascending=False)
print("Category Performance:")
print(by_category)

cat_pivot=orders.pivot_table(index="month",columns="category",values="amount",aggfunc="sum").fillna(0)
print("\nMonth by Category Pivot Table (First 3 rows):")
print(cat_pivot.head(3))

print("\n=== FIND YOUR BEST CUSTOMERS (80/20 RULE) ===")
spend = orders.groupby("customer_id")["amount"].sum().sort_values(ascending=False)
top_10_percent_count = len(spend) // 10
top_share = spend.head(top_10_percent_count).sum() / spend.sum()
print(f"Top 10% of customers bring {top_share:.0%} of revenue")

print("\n===  VISUALIZATIONS ===")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('E-Commerce Sales Analysis Dashboard', fontsize=16, fontweight='bold')

# Chart 1: Monthly Trend
monthly_plot = monthly.reset_index()
monthly_plot['month'] = monthly_plot['month'].astype(str)
sns.lineplot(data=monthly_plot, x='month', y='amount', marker='o', ax=axes[0], color='blue')

# Mark Best and Worst Month (Per Step 4 instructions)
best_idx = monthly_plot['amount'].idxmax()
worst_idx = monthly_plot['amount'].idxmin()
axes[0].scatter(monthly_plot['month'][best_idx], monthly_plot['amount'][best_idx], color='green', s=120, zorder=5, label='Best Month')
axes[0].scatter(monthly_plot['month'][worst_idx], monthly_plot['amount'][worst_idx], color='red', s=120, zorder=5, label='Worst Month')

axes[0].set_title('Revenue Peaks in May, Dips in Feb')
axes[0].set_xlabel('Month')
axes[0].set_ylabel('Total Revenue ($)')
axes[0].tick_params(axis='x', rotation=45)
axes[0].legend()

# Chart 2: Category Performance
by_category_plot = by_category.reset_index()
sns.barplot(data=by_category_plot, x='sum', y='category', ax=axes[1], palette='viridis',hue='category',legend=False)
axes[1].set_title('Fashion Drives the Most Revenue')
axes[1].set_xlabel('Total Revenue ($)')
axes[1].set_ylabel('Category')

# Chart 3: Customer Pareto
axes[2].plot(range(1, len(spend) + 1), spend.cumsum() / spend.sum() * 100, color='green')
axes[2].axhline(80, color='red', linestyle='--', label='80% Revenue')
axes[2].set_title(f'Top 10% of Customers Bring {top_share:.0%} of Revenue')
axes[2].set_xlabel('Number of Customers (Sorted by Spend)')
axes[2].set_ylabel('Cumulative Revenue (%)')
axes[2].legend()

plt.tight_layout()
plt.savefig("sales_trend_dashboard.png", dpi=150, bbox_inches='tight')
plt.show()
