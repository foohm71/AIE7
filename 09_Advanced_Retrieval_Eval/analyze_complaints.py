#!/usr/bin/env python3
"""
Comprehensive Analysis of Student Loan Complaints Data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('default')
sns.set_palette("husl")

def load_and_clean_data():
    """Load and perform initial data cleaning"""
    print("Loading complaints data...")
    df = pd.read_csv('data/complaints.csv')
    
    # Convert date columns to datetime
    df['Date received'] = pd.to_datetime(df['Date received'], format='%m/%d/%y', errors='coerce')
    df['Date sent to company'] = pd.to_datetime(df['Date sent to company'], format='%m/%d/%y', errors='coerce')
    
    # Extract year and month for analysis
    df['Year'] = df['Date received'].dt.year
    df['Month'] = df['Date received'].dt.month
    df['Year_Month'] = df['Date received'].dt.to_period('M')
    
    return df

def basic_statistics(df):
    """Generate basic statistics about the dataset"""
    print("\n" + "="*60)
    print("BASIC STATISTICS")
    print("="*60)
    
    print(f"Total number of complaints: {len(df):,}")
    print(f"Date range: {df['Date received'].min().strftime('%Y-%m-%d')} to {df['Date received'].max().strftime('%Y-%m-%d')}")
    print(f"Unique companies: {df['Company'].nunique()}")
    print(f"Unique states: {df['State'].nunique()}")
    print(f"Unique complaint IDs: {df['Complaint ID'].nunique()}")
    
    # Check for missing values
    print(f"\nMissing values:")
    missing_data = df.isnull().sum()
    for col, missing in missing_data[missing_data > 0].items():
        print(f"  {col}: {missing:,} ({missing/len(df)*100:.1f}%)")

def analyze_products_and_issues(df):
    """Analyze product types and issues"""
    print("\n" + "="*60)
    print("PRODUCT AND ISSUE ANALYSIS")
    print("="*60)
    
    # Product analysis
    print("\nProduct Distribution:")
    product_counts = df['Product'].value_counts()
    for product, count in product_counts.items():
        print(f"  {product}: {count:,} ({count/len(df)*100:.1f}%)")
    
    # Sub-product analysis
    print("\nSub-product Distribution:")
    subproduct_counts = df['Sub-product'].value_counts()
    for subproduct, count in subproduct_counts.head(10).items():
        print(f"  {subproduct}: {count:,} ({count/len(df)*100:.1f}%)")
    
    # Issue analysis
    print("\nTop Issues:")
    issue_counts = df['Issue'].value_counts()
    for issue, count in issue_counts.head(10).items():
        print(f"  {issue}: {count:,} ({count/len(df)*100:.1f}%)")
    
    # Sub-issue analysis
    print("\nTop Sub-issues:")
    subissue_counts = df['Sub-issue'].value_counts()
    for subissue, count in subissue_counts.head(10).items():
        print(f"  {subissue}: {count:,} ({count/len(df)*100:.1f}%)")

def analyze_companies(df):
    """Analyze complaints by company"""
    print("\n" + "="*60)
    print("COMPANY ANALYSIS")
    print("="*60)
    
    # Top companies by complaint count
    print("\nTop 10 Companies by Complaint Count:")
    company_counts = df['Company'].value_counts()
    for company, count in company_counts.head(10).items():
        print(f"  {company}: {count:,} complaints")
    
    # Company response analysis
    print("\nCompany Response Analysis:")
    response_counts = df['Company response to consumer'].value_counts()
    for response, count in response_counts.items():
        print(f"  {response}: {count:,} ({count/len(df)*100:.1f}%)")
    
    # Timely response analysis
    print("\nTimely Response Analysis:")
    timely_counts = df['Timely response?'].value_counts()
    for timely, count in timely_counts.items():
        print(f"  {timely}: {count:,} ({count/len(df)*100:.1f}%)")

def analyze_geographic_distribution(df):
    """Analyze geographic distribution of complaints"""
    print("\n" + "="*60)
    print("GEOGRAPHIC ANALYSIS")
    print("="*60)
    
    # State analysis
    print("\nTop 15 States by Complaint Count:")
    state_counts = df['State'].value_counts()
    for state, count in state_counts.head(15).items():
        print(f"  {state}: {count:,} complaints")
    
    # ZIP code analysis (first 3 digits for privacy)
    df['ZIP_prefix'] = df['ZIP code'].astype(str).str[:3]
    zip_counts = df['ZIP_prefix'].value_counts()
    print("\nTop 10 ZIP Code Prefixes:")
    for zip_prefix, count in zip_counts.head(10).items():
        print(f"  {zip_prefix}XX: {count:,} complaints")

def analyze_temporal_trends(df):
    """Analyze temporal trends in complaints"""
    print("\n" + "="*60)
    print("TEMPORAL TREND ANALYSIS")
    print("="*60)
    
    # Monthly trends
    monthly_counts = df.groupby('Year_Month').size()
    print(f"\nComplaints by month (last 12 months):")
    for period, count in monthly_counts.tail(12).items():
        print(f"  {period}: {count:,} complaints")
    
    # Year analysis
    year_counts = df.groupby('Year').size()
    print(f"\nComplaints by year:")
    for year, count in year_counts.items():
        print(f"  {year}: {count:,} complaints")

def analyze_consumer_disputes(df):
    """Analyze consumer dispute patterns"""
    print("\n" + "="*60)
    print("CONSUMER DISPUTE ANALYSIS")
    print("="*60)
    
    dispute_counts = df['Consumer disputed?'].value_counts()
    print("\nConsumer Dispute Status:")
    for status, count in dispute_counts.items():
        print(f"  {status}: {count:,} ({count/len(df)*100:.1f}%)")
    
    # Cross-tabulation with company response
    print("\nConsumer Disputes vs Company Response:")
    dispute_response = pd.crosstab(df['Consumer disputed?'], df['Company response to consumer'])
    print(dispute_response)

def analyze_narrative_length(df):
    """Analyze the length of complaint narratives"""
    print("\n" + "="*60)
    print("NARRATIVE ANALYSIS")
    print("="*60)
    
    # Calculate narrative lengths
    df['narrative_length'] = df['Consumer complaint narrative'].str.len()
    
    print(f"\nNarrative Length Statistics:")
    print(f"  Mean length: {df['narrative_length'].mean():.0f} characters")
    print(f"  Median length: {df['narrative_length'].median():.0f} characters")
    print(f"  Min length: {df['narrative_length'].min():.0f} characters")
    print(f"  Max length: {df['narrative_length'].max():.0f} characters")
    
    # Length distribution
    print(f"\nNarrative Length Distribution:")
    length_ranges = [
        (0, 500, "Very Short (0-500 chars)"),
        (500, 1000, "Short (500-1000 chars)"),
        (1000, 2000, "Medium (1000-2000 chars)"),
        (2000, 5000, "Long (2000-5000 chars)"),
        (5000, float('inf'), "Very Long (5000+ chars)")
    ]
    
    for min_len, max_len, label in length_ranges:
        if max_len == float('inf'):
            count = len(df[df['narrative_length'] >= min_len])
        else:
            count = len(df[(df['narrative_length'] >= min_len) & (df['narrative_length'] < max_len)])
        print(f"  {label}: {count:,} ({count/len(df)*100:.1f}%)")

def analyze_submission_methods(df):
    """Analyze how complaints were submitted"""
    print("\n" + "="*60)
    print("SUBMISSION METHOD ANALYSIS")
    print("="*60)
    
    submission_counts = df['Submitted via'].value_counts()
    print("\nSubmission Methods:")
    for method, count in submission_counts.items():
        print(f"  {method}: {count:,} ({count/len(df)*100:.1f}%)")

def analyze_consent_provided(df):
    """Analyze consumer consent patterns"""
    print("\n" + "="*60)
    print("CONSENT ANALYSIS")
    print("="*60)
    
    consent_counts = df['Consumer consent provided?'].value_counts()
    print("\nConsumer Consent Status:")
    for status, count in consent_counts.items():
        print(f"  {status}: {count:,} ({count/len(df)*100:.1f}%)")

def generate_summary_report(df):
    """Generate a comprehensive summary report"""
    print("\n" + "="*60)
    print("SUMMARY REPORT")
    print("="*60)
    
    print(f"\nDataset Overview:")
    print(f"  • Total complaints: {len(df):,}")
    print(f"  • Time period: {df['Date received'].min().strftime('%B %Y')} to {df['Date received'].max().strftime('%B %Y')}")
    print(f"  • Primary product: {df['Product'].mode().iloc[0]}")
    print(f"  • Most common issue: {df['Issue'].mode().iloc[0]}")
    print(f"  • Top company: {df['Company'].mode().iloc[0]}")
    print(f"  • Most active state: {df['State'].mode().iloc[0]}")
    
    # Response time analysis
    timely_rate = (df['Timely response?'] == 'Yes').mean() * 100
    print(f"  • Timely response rate: {timely_rate:.1f}%")
    
    # Most common response type
    most_common_response = df['Company response to consumer'].mode().iloc[0]
    print(f"  • Most common company response: {most_common_response}")

def main():
    """Main analysis function"""
    print("STUDENT LOAN COMPLAINTS DATA ANALYSIS")
    print("="*60)
    
    # Load data
    df = load_and_clean_data()
    
    # Perform analyses
    basic_statistics(df)
    analyze_products_and_issues(df)
    analyze_companies(df)
    analyze_geographic_distribution(df)
    analyze_temporal_trends(df)
    analyze_consumer_disputes(df)
    analyze_narrative_length(df)
    analyze_submission_methods(df)
    analyze_consent_provided(df)
    generate_summary_report(df)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main() 