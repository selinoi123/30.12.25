

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import stats


class InsightsEngine:
    
    def __init__(self, df: pd.DataFrame, statistical_results: Dict = None):
        """Initialize with data and optional pre-computed results."""
        self.df = df
        self.stats = statistical_results or {}
        self.insights = []
        
    def generate_all_insights(self) -> List[Dict]:
        """
        Generate all insights from the data.
        
        Returns:
        --------
        List[Dict]
            List of insights with priority, category, and description
        """
        print("\n🔍 Generating insights...")
        
        self._analyze_distributions()
        self._analyze_correlations()
        self._analyze_group_differences()
        self._analyze_time_patterns()
        self._analyze_customer_segments()
        self._identify_opportunities()
        
        # Sort by priority
        self.insights.sort(key=lambda x: x['priority'], reverse=True)
        
        print(f"   ✅ Generated {len(self.insights)} insights")
        return self.insights
    
    def _add_insight(self, title: str, description: str, category: str, priority: int, evidence: str, implication: str):

        self.insights.append({
            'title': title,
            'description': description,
            'category': category,
            'priority': priority,  # 1-10
            'evidence': evidence,
            'implication': implication
        })
    
    def _analyze_distributions(self):
        
        if 'purchase_amount' not in self.df.columns:
            return
            
        amount = self.df['purchase_amount']
        
        # Skewness analysis
        skew = amount.skew()
        if abs(skew) > 1:
            direction = "ימינה (רכישות גבוהות נדירות)" if skew > 0 else "שמאלה"
            self._add_insight(
                title="התפלגות לא סימטרית של ההוצאות",
                description=f"הנתונים מראים סטייה {direction}. ממוצע: ₪{amount.mean():.0f}, חציון: ₪{amount.median():.0f}",
                category="distribution",
                priority=6,
                evidence=f"Skewness = {skew:.2f}",
                implication="יש לקוחות VIP עם רכישות גבוהות משמעותית שדורשים תשומת לב מיוחדת"
            )
        
        # Top spenders analysis
        top_10_pct = amount.quantile(0.9)
        top_spenders = self.df[amount >= top_10_pct]
        if len(top_spenders) > 0:
            top_total = top_spenders['purchase_amount'].sum()
            all_total = amount.sum()
            top_pct_revenue = (top_total / all_total) * 100
            
            if top_pct_revenue > 30:
                self._add_insight(
                    title="ריכוז הכנסות בלקוחות מעטים",
                    description=f"10% מהלקוחות העליונים אחראים ל-{top_pct_revenue:.0f}% מההכנסות",
                    category="distribution",
                    priority=8,
                    evidence=f"Top 10% threshold: ₪{top_10_pct:.0f}+",
                    implication="צריך תוכנית נאמנות ממוקדת ללקוחות VIP"
                )
    
    def _analyze_correlations(self):
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        if 'purchase_amount' in numeric_cols and 'session_duration_minutes' in numeric_cols:
            corr, p_value = stats.pearsonr(
                self.df['purchase_amount'].dropna(), 
                self.df['session_duration_minutes'].dropna()
            )
            
            if p_value < 0.05 and abs(corr) > 0.2:
                direction = "ארוך יותר" if corr > 0 else "קצר יותר"
                self._add_insight(
                    title="קשר בין זמן באתר לסכום הרכישה",
                    description=f"לקוחות ששוהים זמן {direction} באתר מוציאים {'יותר' if corr > 0 else 'פחות'} כסף",
                    category="correlation",
                    priority=7,
                    evidence=f"r = {corr:.3f}, p = {p_value:.4f}",
                    implication="שיפור חווית המשתמש להארכת זמן השהייה יכול להגדיל הכנסות"
                )
        
        if 'purchase_amount' in numeric_cols and 'pages_viewed' in numeric_cols:
            corr, p_value = stats.pearsonr(
                self.df['purchase_amount'].dropna(), 
                self.df['pages_viewed'].dropna()
            )
            
            if p_value < 0.05 and abs(corr) > 0.2:
                self._add_insight(
                    title="קשר בין צפיות בעמודים לרכישה",
                    description=f"ככל שהלקוח צופה ביותר עמודים, הוא {'מוציא יותר' if corr > 0 else 'מוציא פחות'}",
                    category="correlation",
                    priority=6,
                    evidence=f"r = {corr:.3f}, p = {p_value:.4f}",
                    implication="מערכת המלצות חזקה יכולה להגדיל חשיפה ורכישות"
                )
    
    def _analyze_group_differences(self):
        
        if 'purchase_amount' not in self.df.columns:
            return
        
        # Device analysis
        if 'device' in self.df.columns:
            device_means = self.df.groupby('device')['purchase_amount'].mean()
            best_device = device_means.idxmax()
            worst_device = device_means.idxmin()
            diff_pct = ((device_means[best_device] - device_means[worst_device]) / device_means[worst_device]) * 100
            
            if diff_pct > 15:
                self._add_insight(
                    title=f"פער משמעותי בין מכשירים",
                    description=f"לקוחות ב-{best_device} מוציאים {diff_pct:.0f}% יותר מלקוחות ב-{worst_device}",
                    category="groups",
                    priority=8,
                    evidence=f"{best_device}: ₪{device_means[best_device]:.0f}, {worst_device}: ₪{device_means[worst_device]:.0f}",
                    implication=f"שיפור חווית ה-{worst_device} יכול להגדיל הכנסות משמעותית"
                )
        
        # Location analysis
        if 'location' in self.df.columns:
            loc_means = self.df.groupby('location')['purchase_amount'].mean()
            top_locations = loc_means.nlargest(3)
            
            self._add_insight(
                title="אזורים עם הוצאה גבוהה",
                description=f"האזורים עם ההוצאה הגבוהה ביותר: {', '.join(top_locations.index.tolist())}",
                category="groups",
                priority=6,
                evidence=f"ממוצעים: {', '.join([f'{loc}: ₪{val:.0f}' for loc, val in top_locations.items()])}",
                implication="פרסום ממוקד גיאוגרפית באזורים הרווחיים"
            )
        
        # Age group analysis
        if 'age_group' in self.df.columns:
            age_means = self.df.groupby('age_group')['purchase_amount'].mean()
            best_age = age_means.idxmax()
            
            self._add_insight(
                title="קבוצת הגיל הרווחית ביותר",
                description=f"לקוחות בגילאי {best_age} מוציאים הכי הרבה (ממוצע: ₪{age_means[best_age]:.0f})",
                category="groups",
                priority=7,
                evidence=f"ממוצע כללי: ₪{self.df['purchase_amount'].mean():.0f}",
                implication=f"להתמקד בשיווק לקבוצת גיל {best_age}"
            )
    
    def _analyze_time_patterns(self):
        
        if 'hour' not in self.df.columns or 'purchase_amount' not in self.df.columns:
            return
        
        hourly_avg = self.df.groupby('hour')['purchase_amount'].mean()
        hourly_count = self.df.groupby('hour').size()
        
        # Peak hours
        peak_value_hour = hourly_avg.idxmax()
        peak_volume_hour = hourly_count.idxmax()
        
        self._add_insight(
            title="שעות השיא",
            description=f"שעת ההוצאה הגבוהה ביותר: {peak_value_hour}:00 (₪{hourly_avg[peak_value_hour]:.0f}). שעת הנפח הגבוה ביותר: {peak_volume_hour}:00",
            category="time",
            priority=7,
            evidence=f"Peak value: {peak_value_hour}:00, Peak volume: {peak_volume_hour}:00",
            implication="לתזמן מבצעים ופרסומות לשעות השיא"
        )
        
        # Weekend effect
        if 'is_weekend' in self.df.columns:
            weekend_avg = self.df[self.df['is_weekend']]['purchase_amount'].mean()
            weekday_avg = self.df[~self.df['is_weekend']]['purchase_amount'].mean()
            diff_pct = ((weekend_avg - weekday_avg) / weekday_avg) * 100
            
            if abs(diff_pct) > 10:
                better = "סוף השבוע" if diff_pct > 0 else "ימי חול"
                self._add_insight(
                    title="הבדל בין סוף השבוע לימי חול",
                    description=f"ב{better} ההוצאה גבוהה יותר ב-{abs(diff_pct):.0f}%",
                    category="time",
                    priority=6,
                    evidence=f"Weekend: ₪{weekend_avg:.0f}, Weekday: ₪{weekday_avg:.0f}",
                    implication=f"לשקול מבצעים מיוחדים ל{'ימי חול' if better == 'סוף השבוע' else 'סוף השבוע'}"
                )
    
    def _analyze_customer_segments(self):
        
        if 'is_returning_customer' in self.df.columns and 'purchase_amount' in self.df.columns:
            returning_avg = self.df[self.df['is_returning_customer']]['purchase_amount'].mean()
            new_avg = self.df[~self.df['is_returning_customer']]['purchase_amount'].mean()
            diff_pct = ((returning_avg - new_avg) / new_avg) * 100
            
            if diff_pct > 0:
                self._add_insight(
                    title="ערך לקוחות חוזרים",
                    description=f"לקוחות חוזרים מוציאים {diff_pct:.0f}% יותר מלקוחות חדשים",
                    category="customers",
                    priority=9,
                    evidence=f"Returning: ₪{returning_avg:.0f}, New: ₪{new_avg:.0f}",
                    implication="להשקיע בשימור לקוחות - תוכניות נאמנות, מבצעים ללקוחות קיימים"
                )
        
        if 'spending_segment' in self.df.columns:
            segment_counts = self.df['spending_segment'].value_counts(normalize=True) * 100
            premium_pct = segment_counts.get('Premium', 0)
            
            if premium_pct > 0:
                self._add_insight(
                    title="פילוח לקוחות לפי הוצאה",
                    description=f"{premium_pct:.1f}% מהלקוחות הם Premium. יש לטפח אותם!",
                    category="customers",
                    priority=7,
                    evidence=f"Segments: {', '.join([f'{s}: {v:.1f}%' for s, v in segment_counts.items()])}",
                    implication="לבנות תוכנית VIP לאחוז העליון"
                )
    
    def _identify_opportunities(self):
        """Identify business opportunities."""
        
        if 'cart_abandoned' in self.df.columns:
            abandonment_rate = self.df['cart_abandoned'].mean() * 100
            
            if abandonment_rate > 30:
                # Potential revenue from reducing abandonment
                if 'purchase_amount' in self.df.columns:
                    avg_cart = self.df['purchase_amount'].mean()
                    abandoned_carts = self.df['cart_abandoned'].sum()
                    potential_revenue = avg_cart * abandoned_carts * 0.3  # Assume 30% recovery
                    
                    self._add_insight(
                        title="הזדמנות: צמצום נטישת עגלה",
                        description=f"שיעור נטישה: {abandonment_rate:.0f}%. הכנסה פוטנציאלית מרידאקשן של 30%: ₪{potential_revenue:,.0f}",
                        category="opportunity",
                        priority=10,
                        evidence=f"Abandoned carts: {abandoned_carts:,}",
                        implication="להטמיע אימיילים לשחזור עגלות, הנחות זמניות, או שיפור חווית Checkout"
                    )
                
                # Device-specific abandonment
                if 'device' in self.df.columns:
                    device_abandonment = self.df.groupby('device')['cart_abandoned'].mean() * 100
                    worst_device = device_abandonment.idxmax()
                    
                    if device_abandonment[worst_device] > abandonment_rate + 5:
                        self._add_insight(
                            title=f"נטישה גבוהה ב-{worst_device}",
                            description=f"שיעור נטישה ב-{worst_device}: {device_abandonment[worst_device]:.0f}% (מעל הממוצע!)",
                            category="opportunity",
                            priority=9,
                            evidence=f"Overall: {abandonment_rate:.0f}%, {worst_device}: {device_abandonment[worst_device]:.0f}%",
                            implication=f"לבדוק את חווית ה-Checkout ב-{worst_device} - כנראה יש בעיה בממשק"
                        )
    
    def get_executive_summary(self) -> str:
        if not self.insights:
            self.generate_all_insights()
        
        top_insights = sorted(self.insights, key=lambda x: x['priority'], reverse=True)[:5]
        
        summary = "📊 סיכום מנהלים\n"
        summary += "=" * 40 + "\n\n"

        summary += "🔑 ממצאים מרכזיים:\n\n"
        for i, insight in enumerate(top_insights, 1):
            summary += f"{i}. **{insight['title']}**\n"
            summary += f"   {insight['description']}\n"
            summary += f"   💡 המשמעות: {insight['implication']}\n\n"
        
        # Quick stats
        if 'purchase_amount' in self.df.columns:
            summary += "\n📈 מספרים מרכזיים:\n"
            summary += f"   • סה״כ רכישות: {len(self.df):,}\n"
            summary += f"   • הכנסה כוללת: ₪{self.df['purchase_amount'].sum():,.0f}\n"
            summary += f"   • ממוצע לעסקה: ₪{self.df['purchase_amount'].mean():.0f}\n"
        
        return summary
    
    def format_insights_for_report(self) -> str:
        """Format insights for HTML report."""
        if not self.insights:
            self.generate_all_insights()
        
        html = "<div class='insights-container'>\n"
        
        for insight in self.insights:
            priority_class = 'high' if insight['priority'] >= 8 else 'medium' if insight['priority'] >= 5 else 'low'
            
            html += f"""
            <div class='insight-card {priority_class}'>
                <h4>{insight['title']}</h4>
                <p class='description'>{insight['description']}</p>
                <p class='evidence'><strong>Evidence:</strong> {insight['evidence']}</p>
                <p class='implication'><strong>💡 Action:</strong> {insight['implication']}</p>
            </div>
            """
        
        html += "</div>"
        return html


if __name__ == '__main__':
    import os
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from src.data_loader import load_and_prepare_data
    
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'ecommerce_data.csv')
    
    if os.path.exists(data_path):
        df, _ = load_and_prepare_data(data_path)
        
        engine = InsightsEngine(df)
        insights = engine.generate_all_insights()
        
        print("\n" + engine.get_executive_summary())
    else:
        print("⚠️ Data file not found. Run generate_sample_data.py first.")
