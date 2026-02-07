"""
Statistical Analysis Module
============================
Comprehensive statistical analysis with proper hypothesis testing.

This module provides:
- Descriptive statistics
- Correlation analysis
- Hypothesis testing (t-tests, chi-square, ANOVA)
- Regression analysis
- Customer segmentation
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import pearsonr, spearmanr, chi2_contingency, ttest_ind, f_oneway
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class StatisticalAnalyzer:
    """
    Professional statistical analysis engine.
    
    מטרה:
    לא רק לחשב - אלא לענות על שאלות מחקר עם ביטחון סטטיסטי
    """
    
    def __init__(self, df: pd.DataFrame):
        """Initialize with DataFrame."""
        self.df = df
        self.results = {}
        
    def descriptive_statistics(self, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Generate comprehensive descriptive statistics.
        
        שאלה שאנחנו עונים עליה:
        "איך נראה ההתפלגות של הנתונים שלנו?"
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        stats_df = self.df[columns].describe()
        
        # Add additional statistics
        additional = pd.DataFrame(index=['skewness', 'kurtosis', 'median', 'mode', 'range'])
        for col in columns:
            additional[col] = [
                self.df[col].skew(),
                self.df[col].kurtosis(),
                self.df[col].median(),
                self.df[col].mode().iloc[0] if len(self.df[col].mode()) > 0 else np.nan,
                self.df[col].max() - self.df[col].min()
            ]
        
        result = pd.concat([stats_df, additional])
        self.results['descriptive'] = result
        return result
    
    def correlation_analysis(self, 
                            columns: Optional[List[str]] = None,
                            method: str = 'pearson',
                            significance_level: float = 0.05) -> Dict:
        """
        Perform correlation analysis with significance testing.
        
        שאלה שאנחנו עונים עליה:
        "אילו משתנים קשורים זה לזה? והאם הקשר הזה אמיתי או מקרי?"
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        df_numeric = self.df[columns].dropna()
        
        # Correlation matrix
        corr_matrix = df_numeric.corr(method=method)
        
        # P-values matrix
        n = len(columns)
        p_values = pd.DataFrame(np.zeros((n, n)), columns=columns, index=columns)
        
        significant_pairs = []
        
        for i, col1 in enumerate(columns):
            for j, col2 in enumerate(columns):
                if i < j:  # Only upper triangle
                    if method == 'pearson':
                        corr, p_val = pearsonr(df_numeric[col1], df_numeric[col2])
                    else:
                        corr, p_val = spearmanr(df_numeric[col1], df_numeric[col2])
                    
                    p_values.loc[col1, col2] = p_val
                    p_values.loc[col2, col1] = p_val
                    
                    if p_val < significance_level and abs(corr) > 0.3:
                        strength = 'strong' if abs(corr) > 0.7 else 'moderate' if abs(corr) > 0.5 else 'weak'
                        direction = 'positive' if corr > 0 else 'negative'
                        significant_pairs.append({
                            'var1': col1,
                            'var2': col2,
                            'correlation': round(corr, 3),
                            'p_value': round(p_val, 4),
                            'strength': strength,
                            'direction': direction,
                            'interpretation': f"{strength.capitalize()} {direction} correlation (r={corr:.3f}, p={p_val:.4f})"
                        })
        
        # Sort by absolute correlation
        significant_pairs.sort(key=lambda x: abs(x['correlation']), reverse=True)
        
        result = {
            'correlation_matrix': corr_matrix,
            'p_values': p_values,
            'significant_correlations': significant_pairs
        }
        
        self.results['correlation'] = result
        return result
    
    def compare_groups(self, 
                      numeric_var: str, 
                      group_var: str,
                      test_type: str = 'auto') -> Dict:
        """
        Compare groups using appropriate statistical tests.
        
        שאלה שאנחנו עונים עליה:
        "האם יש הבדל אמיתי בין הקבוצות, או שזה סתם רעש?"
        
        Parameters:
        -----------
        numeric_var : str
            The numeric variable to compare
        group_var : str
            The grouping variable
        test_type : str
            'auto', 'ttest', 'anova', 'mannwhitney'
        """
        groups = self.df.groupby(group_var)[numeric_var].apply(list).to_dict()
        group_names = list(groups.keys())
        n_groups = len(group_names)
        
        # Calculate group statistics
        group_stats = {}
        for name, values in groups.items():
            values = [v for v in values if not pd.isna(v)]
            if values:
                group_stats[name] = {
                    'n': len(values),
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'median': np.median(values)
                }
        
        # Choose appropriate test
        if test_type == 'auto':
            test_type = 'ttest' if n_groups == 2 else 'anova'
        
        # Perform test
        clean_groups = [[v for v in groups[g] if not pd.isna(v)] for g in group_names]
        
        if test_type == 'ttest' and n_groups == 2:
            statistic, p_value = ttest_ind(clean_groups[0], clean_groups[1])
            test_name = "Independent Samples t-test"
        elif test_type == 'anova' or n_groups > 2:
            statistic, p_value = f_oneway(*clean_groups)
            test_name = "One-way ANOVA"
        else:
            from scipy.stats import mannwhitneyu
            statistic, p_value = mannwhitneyu(clean_groups[0], clean_groups[1])
            test_name = "Mann-Whitney U test"
        
        # Effect size (Cohen's d for 2 groups)
        effect_size = None
        effect_interpretation = None
        if n_groups == 2:
            n1, n2 = len(clean_groups[0]), len(clean_groups[1])
            var1, var2 = np.var(clean_groups[0]), np.var(clean_groups[1])
            pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
            if pooled_std > 0:
                effect_size = (np.mean(clean_groups[0]) - np.mean(clean_groups[1])) / pooled_std
                abs_d = abs(effect_size)
                effect_interpretation = (
                    'negligible' if abs_d < 0.2 else
                    'small' if abs_d < 0.5 else
                    'medium' if abs_d < 0.8 else
                    'large'
                )
        
        # Build interpretation
        is_significant = p_value < 0.05
        if is_significant:
            interpretation = f"התוצאות מראות הבדל סטטיסטית מובהק בין הקבוצות (p={p_value:.4f}). "
            if effect_size is not None:
                interpretation += f"גודל האפקט הוא {effect_interpretation} (d={effect_size:.3f})."
        else:
            interpretation = f"לא נמצא הבדל סטטיסטי מובהק בין הקבוצות (p={p_value:.4f}). ההבדלים שנראים עשויים להיות מקריים."
        
        result = {
            'test_name': test_name,
            'statistic': statistic,
            'p_value': p_value,
            'is_significant': is_significant,
            'effect_size': effect_size,
            'effect_interpretation': effect_interpretation,
            'group_statistics': group_stats,
            'interpretation': interpretation
        }
        
        return result
    
    def chi_square_test(self, var1: str, var2: str) -> Dict:
        """
        Perform chi-square test for independence between categorical variables.
        
        שאלה שאנחנו עונים עליה:
        "האם יש קשר בין שני משתנים קטגוריאליים?"
        """
        contingency_table = pd.crosstab(self.df[var1], self.df[var2])
        chi2, p_value, dof, expected = chi2_contingency(contingency_table)
        
        # Cramér's V for effect size
        n = contingency_table.sum().sum()
        min_dim = min(contingency_table.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0
        
        effect_interpretation = (
            'negligible' if cramers_v < 0.1 else
            'small' if cramers_v < 0.3 else
            'medium' if cramers_v < 0.5 else
            'large'
        )
        
        is_significant = p_value < 0.05
        if is_significant:
            interpretation = f"קיים קשר מובהק סטטיסטית בין {var1} ל-{var2} (χ²={chi2:.2f}, p={p_value:.4f}). עוצמת הקשר היא {effect_interpretation} (V={cramers_v:.3f})."
        else:
            interpretation = f"לא נמצא קשר מובהק בין {var1} ל-{var2} (p={p_value:.4f})."
        
        return {
            'chi_square': chi2,
            'p_value': p_value,
            'degrees_of_freedom': dof,
            'contingency_table': contingency_table,
            'expected_frequencies': pd.DataFrame(expected, 
                                                 index=contingency_table.index,
                                                 columns=contingency_table.columns),
            'cramers_v': cramers_v,
            'effect_interpretation': effect_interpretation,
            'is_significant': is_significant,
            'interpretation': interpretation
        }
    
    def regression_analysis(self, 
                           target: str, 
                           features: List[str]) -> Dict:
        """
        Perform multiple regression analysis.
        
        שאלה שאנחנו עונים עליה:
        "אילו גורמים משפיעים הכי הרבה על המשתנה שמעניין אותנו?"
        """
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
        
        # Prepare data
        df_clean = self.df[features + [target]].dropna()
        X = df_clean[features]
        y = df_clean[target]
        
        # Handle categorical variables
        X_encoded = pd.get_dummies(X, drop_first=True)
        
        # Standardize for comparable coefficients
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_encoded)
        
        # Fit model
        model = LinearRegression()
        model.fit(X_scaled, y)
        
        # Calculate R-squared
        r_squared = model.score(X_scaled, y)
        
        # Feature importance (standardized coefficients)
        feature_importance = pd.DataFrame({
            'feature': X_encoded.columns,
            'coefficient': model.coef_,
            'abs_coefficient': np.abs(model.coef_)
        }).sort_values('abs_coefficient', ascending=False)
        
        # Interpretation
        top_features = feature_importance.head(3)['feature'].tolist()
        interpretation = f"המודל מסביר {r_squared*100:.1f}% מהשונות ב-{target}. "
        interpretation += f"הגורמים המשפיעים ביותר הם: {', '.join(top_features)}."
        
        return {
            'r_squared': r_squared,
            'coefficients': dict(zip(X_encoded.columns, model.coef_)),
            'intercept': model.intercept_,
            'feature_importance': feature_importance,
            'interpretation': interpretation
        }
    
    def segment_customers(self, 
                         features: List[str], 
                         n_segments: int = 4) -> Tuple[pd.DataFrame, Dict]:
        """
        Perform customer segmentation using K-Means clustering.
        
        שאלה שאנחנו עונים עליה:
        "האם יש קבוצות שונות של לקוחות? מה מאפיין כל קבוצה?"
        """
        # Prepare data
        df_cluster = self.df[features].dropna()
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_cluster)
        
        # Cluster
        kmeans = KMeans(n_clusters=n_segments, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)
        
        # Add clusters to original data
        df_result = self.df.copy()
        df_result.loc[df_cluster.index, 'segment'] = clusters
        
        # Analyze segments
        segment_profiles = {}
        for segment in range(n_segments):
            mask = df_result['segment'] == segment
            segment_data = df_result[mask]
            
            profile = {
                'size': len(segment_data),
                'percentage': len(segment_data) / len(df_result) * 100
            }
            
            for col in features:
                if pd.api.types.is_numeric_dtype(df_result[col]):
                    profile[f'{col}_mean'] = segment_data[col].mean()
            
            segment_profiles[f'Segment_{segment}'] = profile
        
        return df_result, segment_profiles


def run_full_analysis(df: pd.DataFrame) -> Dict:
    """
    Run a complete statistical analysis pipeline.
    
    Parameters:
    -----------
    df : pd.DataFrame
        The dataset to analyze
        
    Returns:
    --------
    Dict
        Complete analysis results
    """
    analyzer = StatisticalAnalyzer(df)
    
    results = {
        'descriptive': analyzer.descriptive_statistics(),
        'correlations': analyzer.correlation_analysis()
    }
    
    # Group comparisons if relevant columns exist
    if 'purchase_amount' in df.columns:
        if 'device' in df.columns:
            results['device_comparison'] = analyzer.compare_groups('purchase_amount', 'device')
        if 'location' in df.columns:
            results['location_comparison'] = analyzer.compare_groups('purchase_amount', 'location')
        if 'gender' in df.columns:
            results['gender_comparison'] = analyzer.compare_groups('purchase_amount', 'gender')
    
    # Chi-square tests
    if 'cart_abandoned' in df.columns and 'device' in df.columns:
        results['abandonment_device'] = analyzer.chi_square_test('cart_abandoned', 'device')
    
    return results


if __name__ == '__main__':
    # Quick test
    import os
    from data_loader import load_and_prepare_data
    
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'ecommerce_data.csv')
    
    if os.path.exists(data_path):
        df, _ = load_and_prepare_data(data_path)
        results = run_full_analysis(df)
        
        print("\n" + "=" * 60)
        print("📊 STATISTICAL ANALYSIS RESULTS")
        print("=" * 60)
        
        if 'device_comparison' in results:
            print("\n📱 Purchase Amount by Device:")
            print(results['device_comparison']['interpretation'])
    else:
        print("⚠️ Data file not found. Run generate_sample_data.py first.")
