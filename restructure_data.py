import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import ast

# Create output directory if it doesn't exist
os.makedirs('_output', exist_ok=True)


# 1.1 Data Cleaning and Typecasting
print("Step 1: Loading the lightcast dataset")
data = pd.read_csv('lightcast_data.csv', low_memory=False)

print("Step 2: Cleaning and typecasting columns")
# Convert date columns to datetime
date_cols = ['POSTED', 'EXPIRED', 'LAST_UPDATED_DATE']
for col in date_cols:
    if col in data.columns:
        data[col] = pd.to_datetime(data[col], errors='coerce')

# Convert numeric columns
numeric_cols = ['SALARY_FROM', 'SALARY_TO', 'MIN_YEARS_EXPERIENCE']
for col in numeric_cols:
    if col in data.columns:
        data[col] = pd.to_numeric(data[col], errors='coerce')

# Handle missing values by replacing NaN with 0
data['SALARY_FROM'] = data['SALARY_FROM'].fillna(0)
data['SALARY_TO'] = data['SALARY_TO'].fillna(0)
data['MIN_YEARS_EXPERIENCE'] = data['MIN_YEARS_EXPERIENCE'].fillna(0)

# Save the cleaned data to the output directory
print("Step 3: Saving cleaned data to _output/lightcast_cleaned.csv...")
data.to_csv('_output/lightcast_cleaned.csv', index=False)



# 1.2 Visualization Questions
print("Step 4: Generating plots")

# Q1: Job Count by State
print("Q1: Job Count by State")
job_counts = data.groupby('STATE_NAME').size().reset_index(name='Job Count')
job_counts = job_counts.sort_values(by='Job Count', ascending=False)

plt.figure(figsize=(12, 6))
sns.barplot(x='STATE_NAME', y='Job Count', data=job_counts)
plt.xticks(rotation=45, ha='right')
plt.title('Number of Jobs by State')
plt.xlabel('State')
plt.ylabel('Job Count')
plt.tight_layout()
plt.savefig('_output/q1_job_count_by_state.png')
plt.close()


# Q2: Jobs in a Specific Industry
print(" -> Generating Q2: Jobs by Industry")
# Top listed industry in the dataset dynamically to ensure it plots successfully
top_industry = data['NAICS2_NAME'].dropna().value_counts().index[0]
print(f"    * Using top industry found: {top_industry}")
industry_data = data[data['NAICS2_NAME'] == top_industry]
industry_counts = industry_data.groupby('STATE_NAME').size().reset_index(name='Job Count').sort_values(by='Job Count', ascending=False)

plt.figure(figsize=(12, 6))
sns.barplot(x='STATE_NAME', y='Job Count', data=industry_counts)
plt.xticks(rotation=45, ha='right')
plt.title(f'Number of {top_industry} Jobs by State')
plt.xlabel('State')
plt.ylabel('Job Count')
plt.tight_layout()
plt.savefig('_output/q2_jobs_by_industry.png')
plt.close()


# Q3: Percentage Change in Jobs for Specific Companies (May 2024 vs Sept 2024)
print(" -> Generating Q3: Percentage Change for Target Companies")
# Using the verified companies are the dataset
target_companies = ['Deloitte', 'Accenture', 'PricewaterhouseCoopers'] 
comp_data = data[data['COMPANY_NAME'].isin(target_companies)].copy()

if not comp_data.empty:
    comp_data['Month'] = comp_data['POSTED'].dt.strftime('%B')
    m_s_data = comp_data[comp_data['Month'].isin(['May', 'September'])]
    comp_counts = m_s_data.groupby(['COMPANY_NAME', 'Month']).size().unstack(fill_value=0)

    if 'May' in comp_counts.columns and 'September' in comp_counts.columns:
        comp_counts['Pct_Change'] = ((comp_counts['September'] - comp_counts['May']) / comp_counts['May']) * 100
        comp_counts = comp_counts.reset_index()

        plt.figure(figsize=(8, 5))
        sns.barplot(x='COMPANY_NAME', y='Pct_Change', data=comp_counts)
        plt.title('Percentage Change in Job Postings (May 2024 to Sept 2024)')
        plt.xlabel('Company')
        plt.ylabel('Percentage Change (%)')
        plt.axhline(0, color='black', linewidth=0.8, linestyle='--')
        plt.tight_layout()
        plt.savefig('_output/q3_pct_change_companies.png')
        plt.close()
    else:
        print("    * May or September data missing for chosen companies. Skipping Q3 plot.")
else:
    print("    * Target companies not found. Skipping Q3 plot.")


# Q4: Average Salary by Industry
print("Q4: Average Salary by Industry")
salary_industry = data.groupby('NAICS2_NAME')[['SALARY_FROM', 'SALARY_TO']].mean().reset_index()
salary_melted = salary_industry.melt(id_vars='NAICS2_NAME', value_vars=['SALARY_FROM', 'SALARY_TO'], 
                                      var_name='Salary_Type', value_name='Average_Salary')

plt.figure(figsize=(10, 8))
sns.barplot(x='Average_Salary', y='NAICS2_NAME', hue='Salary_Type', data=salary_melted)
plt.title('Average Salary Range by Industry')
plt.xlabel('Salary ($)')
plt.ylabel('Industry (NAICS2)')
plt.tight_layout()
plt.savefig('_output/q4_average_salary_by_industry.png')
plt.close()


# Q5: Skills Distribution in Job Postings
print("Q5: Top 10 Skills")
# Cleanly parse the JSON strings in SKILLS_NAME into actual Python lists
def parse_skills(x):
    if pd.isna(x) or str(x).strip() == "":
        return []
    try:
        return ast.literal_eval(x)
    except (ValueError, SyntaxError):
        # Fallback if there are formatting anomalies
        return [s.strip('"[] \n') for s in str(x).split(',')]

# Apply the parsing function and flatten the lists
all_skills = []
for skill_list in data['SKILLS_NAME'].dropna().apply(parse_skills):
    all_skills.extend(skill_list)

# Filter out any lingering empty strings or structural artifacts
all_skills = [s for s in all_skills if s.strip()]

# Count occurrences and build the top 10 DataFrame
skill_counts = Counter(all_skills).most_common(10)
skill_df = pd.DataFrame(skill_counts, columns=['Skill', 'Count'])

# Plot a gorgeous, human-readable horizontal bar chart
plt.figure(figsize=(12, 6))
sns.barplot(x='Count', y='Skill', data=skill_df, palette='Blues_r')
plt.title('Top 10 Most Frequently Mentioned Skills')
plt.xlabel('Frequency')
plt.ylabel('Skill')
plt.tight_layout()

# Save over the old unreadable chart
plt.savefig('_output/q1_job_count_by_state.png' if False else '_output/q5_top_skills.png')
plt.close()

print("Question 5 updated successfully with readable names!")