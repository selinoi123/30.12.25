"""
Visualizations Module
=====================
Professional data visualizations with context and purpose.

This module creates:
- Distribution plots
- Correlation heatmaps
- Time series analysis
- Group comparisons
- Export functionality
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import os
import warnings
warnings.filterwarnings('ignore')

# Set style for professional look
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = [12, 8]
plt.rcParams['figure.dpi'] = 100
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Color palette
COLORS = {
    'primary': '#2563eb',
    'secondary': '#7c3aed',
    'success': '#10b981',
    'warning': '#f59e0b',
    'danger': '#ef4444',
    'info': '#06b6d4',
    'palette': ['#2563eb', '#7c3aed', '#10b981', '#f59e0b', '#ef4444', '#06b6d4']
}


class Visualizer:
    """
    Professional visualization engine with meaningful context.
    
    מטרה:
    כל גרף צריך לספר סיפור ולתמוך במסקנה
    """
    
    def __init__(self, df: pd.DataFrame, output_dir: str = 'outputs'):
        """Initialize visualizer."""
        self.df = df
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.figures = {}
        
    def save_figure(self, name: str, fig: plt.Figure) -> str:
        """Save figure and return path."""
        path = os.path.join(self.output_dir, f'{name}.png')
        fig.savefig(path, bbox_inches='tight', dpi=150, facecolor='white')
        plt.close(fig)
        self.figures[name] = path
        return path
    
    def plot_distribution(self, 
                         column: str, 
                         title: str = None,
                         question: str = None) -> str:
        """
        Create distribution plot with insights.
        
        שאלה שהגרף עונה עליה:
        "איך מתפלג המשתנה הזה? האם יש דפוסים מעניינים?"
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        data = self.df[column].dropna()
        
        # Histogram with KDE
        ax1 = axes[0]
        sns.histplot(data, kde=True, color=COLORS['primary'], ax=ax1, alpha=0.7)
        ax1.axvline(data.mean(), color=COLORS['danger'], linestyle='--', label=f'Mean: {data.mean():.2f}')
        ax1.axvline(data.median(), color=COLORS['success'], linestyle='--', label=f'Median: {data.median():.2f}')
        ax1.legend()
        ax1.set_title(f'Distribution of {column}')
        ax1.set_xlabel(column)
        ax1.set_ylabel('Frequency')
        
        # Box plot
        ax2 = axes[1]
        sns.boxplot(y=data, color=COLORS['secondary'], ax=ax2)
        ax2.set_title(f'Box Plot of {column}')
        ax2.set_ylabel(column)
        
        # Add stats annotation
        stats_text = f'n={len(data):,}\nMean={data.mean():.2f}\nStd={data.std():.2f}'
        ax2.text(0.3, data.max() * 0.9, stats_text, fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Main title
        main_title = title or f'Analysis of {column}'
        if question:
            main_title += f'\n(Research Question: {question})'
        fig.suptitle(main_title, fontsize=14, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        return self.save_figure(f'distribution_{column}', fig)
    
    def plot_correlation_heatmap(self, 
                                 columns: Optional[List[str]] = None,
                                 title: str = "Correlation Matrix") -> str:
        """
        Create correlation heatmap with annotations.
        
        שאלה שהגרף עונה עליה:
        "אילו משתנים קשורים זה לזה?"
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        corr_matrix = self.df[columns].corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, 
                   mask=mask,
                   annot=True, 
                   fmt='.2f',
                   cmap='RdBu_r',
                   center=0,
                   square=True,
                   linewidths=0.5,
                   cbar_kws={'shrink': 0.8},
                   ax=ax)
        
        ax.set_title(title + '\n(Research Question: Which variables are related?)', 
                    fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        return self.save_figure('correlation_heatmap', fig)
    
    def plot_group_comparison(self, numeric_var: str, group_var: str, title: str = None, question: str = None) -> str:
        """
        Compare groups with box plots and statistics.
        
        שאלה שהגרף עונה עליה:
        "האם יש הבדלים בין הקבוצות?"
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Box plot
        ax1 = axes[0]
        order = self.df.groupby(group_var)[numeric_var].median().sort_values(ascending=False).index
        sns.boxplot(x=group_var, y=numeric_var, data=self.df, 
                   order=order, palette=COLORS['palette'], ax=ax1)
        ax1.set_title(f'{numeric_var} by {group_var}', fontweight='bold')
        ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')
        
        # Bar plot with means
        ax2 = axes[1]
        means = self.df.groupby(group_var)[numeric_var].mean().sort_values(ascending=False)
        stds = self.df.groupby(group_var)[numeric_var].std()
        
        bars = ax2.bar(range(len(means)), means.values, 
                      color=COLORS['palette'][:len(means)], alpha=0.8)
        ax2.errorbar(range(len(means)), means.values, yerr=stds[means.index].values,
                    fmt='none', color='black', capsize=5)
        ax2.set_xticks(range(len(means)))
        ax2.set_xticklabels(means.index, rotation=45, ha='right')
        ax2.set_title(f'Mean {numeric_var} by {group_var}', fontweight='bold')
        ax2.set_ylabel(f'Mean {numeric_var}')
        
        # Add value labels on bars
        for bar, val in zip(bars, means.values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + stds.max()*0.1,
                    f'{val:.0f}', ha='center', va='bottom', fontsize=10)
        
        # Main title
        main_title = title or f'{numeric_var} Comparison by {group_var}'
        if question:
            main_title = f'Research Question: {question}\n{main_title}'
        fig.suptitle(main_title, fontsize=14, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        return self.save_figure(f'comparison_{group_var}_{numeric_var}', fig)
    
    def plot_time_series(self,
                        value_col: str,
                        time_col: str = 'timestamp',
                        agg_period: str = 'D') -> str:
        """
        Plot time series analysis.
        
        שאלה שהגרף עונה עליה:
        "האם יש מגמות לאורך זמן?"
        """
        df_ts = self.df.copy()
        df_ts[time_col] = pd.to_datetime(df_ts[time_col])
        df_ts = df_ts.set_index(time_col)
        
        # Aggregate by period
        if agg_period == 'D':
            resampled = df_ts.resample('D')[value_col].agg(['mean', 'count'])
            period_label = 'Daily'
        elif agg_period == 'W':
            resampled = df_ts.resample('W')[value_col].agg(['mean', 'count'])
            period_label = 'Weekly'
        else:
            resampled = df_ts.resample('M')[value_col].agg(['mean', 'count'])
            period_label = 'Monthly'
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Mean over time
        ax1 = axes[0]
        ax1.plot(resampled.index, resampled['mean'], 
                color=COLORS['primary'], linewidth=2, marker='o', markersize=4)
        ax1.fill_between(resampled.index, resampled['mean'], alpha=0.3, color=COLORS['primary'])
        ax1.set_title(f'{period_label} Average {value_col} Over Time', fontweight='bold')
        ax1.set_xlabel('Date')
        ax1.set_ylabel(f'Average {value_col}')
        
        # Add trend line
        z = np.polyfit(range(len(resampled)), resampled['mean'].values, 1)
        p = np.poly1d(z)
        ax1.plot(resampled.index, p(range(len(resampled))), 
                color=COLORS['danger'], linestyle='--', label='Trend')
        ax1.legend()
        
        # Volume over time
        ax2 = axes[1]
        ax2.bar(resampled.index, resampled['count'], 
               color=COLORS['secondary'], alpha=0.7)
        ax2.set_title(f'{period_label} Transaction Volume', fontweight='bold')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Number of Transactions')
        
        fig.suptitle(f'Time Series Analysis: {value_col}\n(Research Question: Are there trends over time?)',
                    fontsize=14, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        return self.save_figure(f'timeseries_{value_col}', fig)
    
    def plot_hourly_pattern(self, 
                           value_col: str,
                           hour_col: str = 'hour') -> str:
        """
        Plot hourly patterns.
        
        שאלה שהגרף עונה עליה:
        "מתי הלקוחות הכי פעילים/מוציאים הכי הרבה?"
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Average value by hour
        ax1 = axes[0]
        hourly_avg = self.df.groupby(hour_col)[value_col].mean()
        colors = [COLORS['primary'] if v >= hourly_avg.mean() else COLORS['secondary'] 
                 for v in hourly_avg.values]
        ax1.bar(hourly_avg.index, hourly_avg.values, color=colors, alpha=0.8)
        ax1.axhline(hourly_avg.mean(), color=COLORS['danger'], linestyle='--', 
                   label=f'Average: {hourly_avg.mean():.0f}')
        ax1.set_xlabel('Hour of Day')
        ax1.set_ylabel(f'Average {value_col}')
        ax1.set_title(f'{value_col} by Hour')
        ax1.legend()
        ax1.set_xticks(range(0, 24, 2))
        
        # Transaction count by hour
        ax2 = axes[1]
        hourly_count = self.df.groupby(hour_col).size()
        peak_hour = hourly_count.idxmax()
        colors = ['gold' if h == peak_hour else COLORS['info'] for h in hourly_count.index]
        ax2.bar(hourly_count.index, hourly_count.values, color=colors, alpha=0.8)
        ax2.set_xlabel('Hour of Day')
        ax2.set_ylabel('Number of Transactions')
        ax2.set_title(f'Transaction Volume by Hour\n(Peak: {peak_hour}:00)')
        ax2.set_xticks(range(0, 24, 2))
        
        fig.suptitle('Research Question: When are customers most active and spending most?',
                    fontsize=14, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        return self.save_figure('hourly_pattern', fig)
    
    def plot_category_analysis(self,
                              category_col: str,
                              value_col: str) -> str:
        """
        Analyze performance by category.
        
        שאלה שהגרף עונה עליה:
        "אילו קטגוריות מביאות הכי הרבה ערך?"
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Total by category
        ax1 = axes[0, 0]
        totals = self.df.groupby(category_col)[value_col].sum().sort_values(ascending=True)
        ax1.barh(totals.index, totals.values, color=COLORS['primary'])
        ax1.set_title(f'Total {value_col} by {category_col}', fontweight='bold')
        ax1.set_xlabel(f'Total {value_col}')
        
        # Count by category (pie chart)
        ax2 = axes[0, 1]
        counts = self.df[category_col].value_counts()
        ax2.pie(counts.values, labels=counts.index, autopct='%1.1f%%',
               colors=COLORS['palette'], startangle=90)
        ax2.set_title(f'Distribution of {category_col}', fontweight='bold')
        
        # Average by category
        ax3 = axes[1, 0]
        avgs = self.df.groupby(category_col)[value_col].mean().sort_values(ascending=True)
        ax3.barh(avgs.index, avgs.values, color=COLORS['secondary'])
        ax3.set_title(f'Average {value_col} by {category_col}', fontweight='bold')
        ax3.set_xlabel(f'Average {value_col}')
        
        # Box plot comparison
        ax4 = axes[1, 1]
        order = self.df.groupby(category_col)[value_col].median().sort_values(ascending=False).index
        sns.boxplot(x=category_col, y=value_col, data=self.df, order=order,
                   palette=COLORS['palette'], ax=ax4)
        ax4.set_xticklabels(ax4.get_xticklabels(), rotation=45, ha='right')
        ax4.set_title(f'{value_col} Distribution by {category_col}', fontweight='bold')
        
        fig.suptitle(f'Category Analysis: {category_col}\n(Which categories bring the most value?)',
                    fontsize=14, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        return self.save_figure(f'category_analysis_{category_col}', fig)
    
    def create_all_visualizations(self) -> Dict[str, str]:
        """Create all standard visualizations."""
        print("\n📊 Creating visualizations...")
        paths = {}
        
        # Distribution of purchase amount
        if 'purchase_amount' in self.df.columns:
            paths['distribution'] = self.plot_distribution(
                'purchase_amount',
                question="How is spending distributed among customers?"
            )
            print("   ✓ Distribution plot")
        
        # Correlation heatmap
        paths['correlation'] = self.plot_correlation_heatmap()
        print("   ✓ Correlation heatmap")
        
        # Group comparisons
        if 'purchase_amount' in self.df.columns:
            if 'device' in self.df.columns:
                paths['device_comparison'] = self.plot_group_comparison(
                    'purchase_amount', 'device',
                    question="Does device type affect spending?"
                )
                print("   ✓ Device comparison")
                
            if 'location' in self.df.columns:
                paths['location_comparison'] = self.plot_group_comparison(
                    'purchase_amount', 'location',
                    question="Which locations have highest spending?"
                )
                print("   ✓ Location comparison")
        
        # Time series
        if 'timestamp' in self.df.columns and 'purchase_amount' in self.df.columns:
            paths['time_series'] = self.plot_time_series('purchase_amount')
            print("   ✓ Time series analysis")
        
        # Hourly pattern
        if 'hour' in self.df.columns and 'purchase_amount' in self.df.columns:
            paths['hourly'] = self.plot_hourly_pattern('purchase_amount')
            print("   ✓ Hourly pattern")
        
        # Category analysis
        if 'category' in self.df.columns and 'purchase_amount' in self.df.columns:
            paths['category'] = self.plot_category_analysis('category', 'purchase_amount')
            print("   ✓ Category analysis")
        
        print(f"\n✅ All visualizations saved to: {self.output_dir}")
        return paths


if __name__ == '__main__':
    # Quick test
    import os
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from src.data_loader import load_and_prepare_data
    
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'ecommerce_data.csv')
    
    if os.path.exists(data_path):
        df, _ = load_and_prepare_data(data_path)
        output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'outputs')
        
        viz = Visualizer(df, output_dir)
        paths = viz.create_all_visualizations()
        
        print("\n📁 Generated files:")
        for name, path in paths.items():
            print(f"   - {name}: {os.path.basename(path)}")
    else:
        print("⚠️ Data file not found. Run generate_sample_data.py first.")
