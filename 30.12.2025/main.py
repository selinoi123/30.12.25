"""
E-Commerce Customer Behavior Analysis
======================================
Professional EDA Portfolio Project

This is the main entry point that orchestrates:
1. Data loading and preparation
2. Statistical analysis
3. Visualization generation
4. Insight extraction
5. Recommendation generation

Research Questions:
1. What influences purchase amount?
2. When do customers buy?
3. Who are the most profitable customers?
4. What predicts cart abandonment?
"""

import os
import sys
import io

# Fix encoding for Windows console with Hebrew/emoji
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_and_prepare_data
from src.statistical_analysis import StatisticalAnalyzer, run_full_analysis
from src.visualizations import Visualizer
from src.insights_engine import InsightsEngine
from src.recommendations import RecommendationsEngine


def print_header():
    """Print project header."""
    print("\n" + "=" * 70)
    print("[CHART] E-COMMERCE CUSTOMER BEHAVIOR ANALYSIS")
    print("   Customer Behavior Analysis for E-Commerce")
    print("=" * 70)
    print("\n[TARGET] Research Questions:")
    print("   1. What influences purchase amount?")
    print("   2. When do customers buy?")
    print("   3. Who are the most profitable?")
    print("   4. What predicts cart abandonment?")
    print("\n" + "-" * 70)


def run_analysis():
    """Run the complete analysis pipeline."""
    
    print_header()
    
    # Paths
    data_path = os.path.join(PROJECT_ROOT, 'data', 'ecommerce_data.csv')
    output_dir = os.path.join(PROJECT_ROOT, 'outputs')
    
    # Check if data exists
    if not os.path.exists(data_path):
        print("\n[!] Data file not found!")
        print("   Running data generator first...")
        from data.generate_sample_data import main as generate_data
        generate_data()
        print()
    
    # =========================================
    # STEP 1: Load and Prepare Data
    # =========================================
    print("\n[1] STEP 1: Loading and Preparing Data")
    print("-" * 40)
    
    df, quality_report = load_and_prepare_data(data_path)
    
    print(f"\n   [+] Dataset ready: {len(df):,} records, {len(df.columns)} features")
    
    # =========================================
    # STEP 2: Statistical Analysis
    # =========================================
    print("\n\n[2] STEP 2: Statistical Analysis")
    print("-" * 40)
    
    analyzer = StatisticalAnalyzer(df)
    
    # Descriptive statistics
    print("\n   [*] Descriptive Statistics:")
    desc_stats = analyzer.descriptive_statistics()
    print(f"      Variables analyzed: {len(desc_stats.columns)}")
    
    # Correlation analysis
    print("\n   [*] Correlation Analysis:")
    corr_results = analyzer.correlation_analysis()
    sig_corr = corr_results['significant_correlations']
    print(f"      Significant correlations found: {len(sig_corr)}")
    for pair in sig_corr[:3]:  # Show top 3
        print(f"      - {pair['var1']} <-> {pair['var2']}: r={pair['correlation']}")
    
    # Group comparisons
    print("\n   [*] Group Comparisons:")
    
    if 'purchase_amount' in df.columns and 'device' in df.columns:
        device_result = analyzer.compare_groups('purchase_amount', 'device')
        print(f"\n      By Device:")
        print(f"      {device_result['interpretation']}")
    
    if 'purchase_amount' in df.columns and 'gender' in df.columns:
        gender_result = analyzer.compare_groups('purchase_amount', 'gender')
        sig_status = "[V] Significant" if gender_result['is_significant'] else "[X] Not significant"
        print(f"\n      By Gender: {sig_status} (p={gender_result['p_value']:.4f})")
    
    # =========================================
    # STEP 3: Visualizations
    # =========================================
    print("\n\n[3] STEP 3: Creating Visualizations")
    print("-" * 40)
    
    viz = Visualizer(df, output_dir)
    chart_paths = viz.create_all_visualizations()
    
    print(f"\n   Saved {len(chart_paths)} charts to: {output_dir}")
    
    # =========================================
    # STEP 4: Generate Insights
    # =========================================
    print("\n\n[4] STEP 4: Generating Insights")
    print("-" * 40)
    
    insights_engine = InsightsEngine(df)
    insights = insights_engine.generate_all_insights()
    
    print(f"\n   Found {len(insights)} insights")
    print("\n   [TOP] Top Insights:")
    for insight in insights[:5]:
        priority = "[!!!]" if insight['priority'] >= 8 else "[!!]" if insight['priority'] >= 5 else "[!]"
        print(f"      {priority} {insight['title']}")
        print(f"         -> {insight['implication']}")
    
    # =========================================
    # STEP 5: Generate Recommendations
    # =========================================
    print("\n\n[5] STEP 5: Generating Recommendations")
    print("-" * 40)
    
    rec_engine = RecommendationsEngine(df, insights)
    recommendations = rec_engine.generate_recommendations()
    
    print(rec_engine.get_summary())
    
    # =========================================
    # SUMMARY
    # =========================================
    print("\n" + "=" * 70)
    print("[OK] ANALYSIS COMPLETE!")
    print("=" * 70)
    
    print("\n[SUMMARY] Executive Summary:")
    print(insights_engine.get_executive_summary())
    
    print("\n[FILES] Output Files:")
    print(f"   Charts saved to: {output_dir}")
    for name, path in chart_paths.items():
        print(f"   - {name}: {os.path.basename(path)}")
    
    print("\n[STAR] What makes this project special:")
    print("   [V] Clear research questions")
    print("   [V] Statistical rigor (not just pretty charts)")
    print("   [V] Actionable insights (not just 'there's a correlation')")
    print("   [V] Business recommendations")
    print()
    print("   'The goal wasn't just to analyze data,")
    print("    but to understand what decisions can be made from it.'")
    print("\n" + "=" * 70)
    
    return {
        'data': df,
        'quality_report': quality_report,
        'statistics': {
            'descriptive': desc_stats,
            'correlations': corr_results
        },
        'charts': chart_paths,
        'insights': insights,
        'recommendations': recommendations
    }


if __name__ == '__main__':
    results = run_analysis()
