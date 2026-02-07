"""
Data Loader & Preprocessor
==========================
Handles data loading, cleaning, and feature engineering.

This module provides:
- CSV/Excel loading with validation
- Missing value handling
- Outlier detection and treatment
- Feature engineering for analysis
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')


class DataLoader:
    """
    Professional data loader with cleaning and preprocessing capabilities.
    
    שאלת מחקר שמניעה את העיבוד:
    "איך אנחנו מכינים את הנתונים כדי לקבל מסקנות אמיתיות?"
    """
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.raw_data = None
        self.cleaned_data = None  # Renamed to avoid conflict with clean_data method
        self.data_quality_report = {}
        
    def load_data(self) -> pd.DataFrame:
        print("📂 Loading data from:", self.filepath)
        
        if self.filepath.endswith('.csv'):
            self.raw_data = pd.read_csv(self.filepath, encoding='utf-8-sig')
        elif self.filepath.endswith(('.xlsx', '.xls')):
            self.raw_data = pd.read_excel(self.filepath)
        else:
            raise ValueError(f"Unsupported file format: {self.filepath}")
        
        print(f"   ✅ Loaded {len(self.raw_data):,} records with {len(self.raw_data.columns)} columns")
        return self.raw_data
    
    def analyze_data_quality(self) -> Dict:
        if self.raw_data is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        df = self.raw_data
        
        report = {
            'total_records': len(df),
            'total_columns': len(df.columns),
            'columns': {},
            'missing_summary': {},
            'data_types': df.dtypes.astype(str).to_dict(),
        }
        
        for col in df.columns:
            col_info = {
                'dtype': str(df[col].dtype),
                'missing_count': df[col].isna().sum(),
                'missing_percent': round(df[col].isna().mean() * 100, 2),
                'unique_values': df[col].nunique(),
            }


            if pd.api.types.is_numeric_dtype(df[col]) and df[col].dtype != bool:
                col_info['min'] = df[col].min()
                col_info['max'] = df[col].max()
                col_info['mean'] = round(df[col].mean(), 2)
                col_info['std'] = round(df[col].std(), 2)
                
                # Detect outliers using IQR
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers = ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
                col_info['outliers_count'] = int(outliers)
                
            report['columns'][col] = col_info
            
            if col_info['missing_count'] > 0:
                report['missing_summary'][col] = col_info['missing_percent']
        
        self.data_quality_report = report
        return report
    
    def print_quality_report(self):
        """Print a formatted data quality report."""
        if not self.data_quality_report:
            self.analyze_data_quality()
        
        report = self.data_quality_report
        
        print("\n" + "=" * 60)
        print("📊 DATA QUALITY REPORT")
        print("=" * 60)
        print(f"\n📈 Overview:")
        print(f"   Total Records: {report['total_records']:,}")
        print(f"   Total Columns: {report['total_columns']}")
        
        if report['missing_summary']:
            print(f"\n⚠️ Missing Values:")
            for col, pct in report['missing_summary'].items():
                print(f"   - {col}: {pct}%")
        else:
            print(f"\n✅ No missing values detected!")
        
        # Check for outliers
        outlier_cols = []
        for col, info in report['columns'].items():
            if 'outliers_count' in info and info['outliers_count'] > 0:
                outlier_cols.append((col, info['outliers_count']))
        
        if outlier_cols:
            print(f"\n📍 Columns with outliers (IQR method):")
            for col, count in outlier_cols:
                print(f"   - {col}: {count} outliers")
        
        print("\n" + "=" * 60)
    
    def clean_data(self, 
                   handle_missing: str = 'auto',
                   handle_outliers: str = 'keep',
                   drop_duplicates: bool = True) -> pd.DataFrame:
        """
        Clean the dataset based on specified strategies.
        
        Parameters:
        -----------
        handle_missing : str
            'auto' - Automatically decide based on data type
            'drop' - Drop rows with missing values
            'fill_mean' - Fill with mean (numeric) or mode (categorical)
            'keep' - Keep as is

        handle_outliers : str
            'keep' - Keep outliers
            'remove' - Remove outlier rows
            'cap' - Cap at IQR boundaries

        drop_duplicates : bool
            Whether to drop duplicate rows

        Returns:
        --------
        pd.DataFrame
            Cleaned dataset
        """
        if self.raw_data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        df = self.raw_data.copy()
        initial_rows = len(df)
        
        print("\n🧹 Cleaning data...")
        
        # Handle duplicates
        if drop_duplicates:
            before = len(df)
            df = df.drop_duplicates()
            if len(df) < before:
                print(f"   - Removed {before - len(df)} duplicate rows")
        
        # Handle missing values
        if handle_missing != 'keep':
            for col in df.columns:
                missing = df[col].isna().sum()
                if missing > 0:
                    if handle_missing == 'drop':
                        df = df.dropna(subset=[col])
                    elif handle_missing in ['fill_mean', 'auto']:
                        if pd.api.types.is_numeric_dtype(df[col]):
                            df[col] = df[col].fillna(df[col].mean())
                        else:
                            df[col] = df[col].fillna(df[col].mode().iloc[0] if len(df[col].mode()) > 0 else 'Unknown')
                        print(f"   - Filled {missing} missing values in '{col}'")
        
        # Handle outliers
        if handle_outliers != 'keep':
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]) and df[col].dtype != bool:
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower = Q1 - 1.5 * IQR
                    upper = Q3 + 1.5 * IQR
                    
                    outliers = ((df[col] < lower) | (df[col] > upper)).sum()
                    if outliers > 0:
                        if handle_outliers == 'remove':
                            df = df[(df[col] >= lower) & (df[col] <= upper)]
                        elif handle_outliers == 'cap':
                            df[col] = df[col].clip(lower, upper)
                        print(f"   - Handled {outliers} outliers in '{col}' (method: {handle_outliers})")
        
        print(f"\n[OK] Cleaning complete: {initial_rows:,} -> {len(df):,} records")
        self.cleaned_data = df
        return df
    
    def engineer_features(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Create additional features for deeper analysis.
        
        למה?
        Feature engineering מאפשר לנו לחקור דפוסים שלא נראים בנתונים הגולמיים
        """
        if df is None:
            df = self.cleaned_data if self.cleaned_data is not None else self.raw_data
        
        df = df.copy()
        print("\n🔧 Engineering features...")
        
        # Time-based features (if timestamp exists)
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['month'] = df['timestamp'].dt.month
            df['week'] = df['timestamp'].dt.isocalendar().week
            df['is_morning'] = df['hour'].between(6, 11) if 'hour' in df.columns else False
            df['is_evening'] = df['hour'].between(18, 23) if 'hour' in df.columns else False
            print("   - Added time-based features")
        
        # Spending segments
        if 'purchase_amount' in df.columns:
            df['spending_segment'] = pd.qcut(
                df['purchase_amount'], 
                q=4, 
                labels=['Low', 'Medium', 'High', 'Premium']
            )
            print("   - Added spending segments")
        
        # Age groups
        if 'age' in df.columns:
            df['age_group'] = pd.cut(
                df['age'],
                bins=[0, 25, 35, 45, 55, 100],
                labels=['18-25', '26-35', '36-45', '46-55', '55+']
            )
            print("   - Added age groups")
        
        # Session engagement level
        if 'session_duration_minutes' in df.columns and 'pages_viewed' in df.columns:
            df['engagement_score'] = (
                (df['session_duration_minutes'] / df['session_duration_minutes'].max()) * 0.5 +
                (df['pages_viewed'] / df['pages_viewed'].max()) * 0.5
            )
            df['engagement_level'] = pd.qcut(
                df['engagement_score'], 
                q=3, 
                labels=['Low', 'Medium', 'High']
            )
            print("   - Added engagement metrics")
        
        print(f"✅ Feature engineering complete: {len(df.columns)} columns now available")
        return df


def load_and_prepare_data(filepath: str) -> Tuple[pd.DataFrame, Dict]:
    loader = DataLoader(filepath)
    loader.load_data()
    quality_report = loader.analyze_data_quality()
    loader.print_quality_report()
    
    clean_df = loader.clean_data(handle_missing='auto', handle_outliers='keep')
    final_df = loader.engineer_features(clean_df)
    
    return final_df, quality_report


if __name__ == '__main__':
    # Quick test
    import os
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'ecommerce_data.csv')
    
    if os.path.exists(data_path):
        df, report = load_and_prepare_data(data_path)
        print("\n📊 Sample of processed data:")
        print(df.head())
    else:
        print("⚠️ Data file not found. Run generate_sample_data.py first.")
