"""
Recommendations Engine
======================
Generate actionable business recommendations from insights.

This module:
- Converts insights into specific actions
- Prioritizes recommendations by impact
- Provides implementation suggestions
- Estimates potential impact
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class Recommendation:
    """Structured recommendation."""
    title: str
    description: str
    category: str
    priority: str  # 'critical', 'high', 'medium', 'low'
    effort: str  # 'quick-win', 'medium', 'long-term'
    expected_impact: str
    implementation_steps: List[str]
    kpis_to_track: List[str]


class RecommendationsEngine:
    """
    Generates actionable recommendations from data insights.
    
    מטרה:
    לא מספיק למצוא תובנות - צריך לתרגם אותן להמלצות פעולה
    
    זה מה שהופך אנליסט טוב למצוין.
    """
    
    def __init__(self, df: pd.DataFrame, insights: List[Dict]):
        """Initialize with data and insights."""
        self.df = df
        self.insights = insights
        self.recommendations = []
        
    def generate_recommendations(self) -> List[Recommendation]:
        """
        Generate recommendations based on insights.
        
        Returns:
        --------
        List[Recommendation]
            Prioritized list of recommendations
        """
        print("\n💡 Generating recommendations...")
        
        # Analyze patterns and generate relevant recommendations
        self._analyze_revenue_opportunities()
        self._analyze_customer_retention()
        self._analyze_channel_optimization()
        self._analyze_cart_abandonment()
        self._analyze_time_optimization()
        
        # Sort by priority
        priority_order = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}
        self.recommendations.sort(key=lambda x: priority_order.get(x.priority, 99))
        
        print(f"   ✅ Generated {len(self.recommendations)} recommendations")
        return self.recommendations
    
    def _analyze_revenue_opportunities(self):
        """Generate revenue-focused recommendations."""
        
        if 'purchase_amount' not in self.df.columns:
            return
        
        # Check for high-value customer concentration
        amount = self.df['purchase_amount']
        top_10_pct = amount.quantile(0.9)
        top_revenue_pct = self.df[amount >= top_10_pct]['purchase_amount'].sum() / amount.sum() * 100
        
        if top_revenue_pct > 30:
            self.recommendations.append(Recommendation(
                title="הקמת תוכנית VIP ללקוחות מובילים",
                description=f"10% העליונים מייצרים {top_revenue_pct:.0f}% מההכנסות. יש לטפח אותם!",
                category="revenue",
                priority="critical",
                effort="medium",
                expected_impact=f"הגדלת שימור לקוחות VIP ב-20% יכולה להוסיף ~{top_revenue_pct * 0.2:.0f}% להכנסות",
                implementation_steps=[
                    "זיהוי לקוחות VIP (10% עליונים לפי הוצאה)",
                    "יצירת מועדון נאמנות עם הטבות בלעדיות",
                    "הקצאת נציג שירות אישי",
                    "מבצעים אקסקלוסיביים לפני הכל",
                    "מעקב חודשי אחר שביעות רצון"
                ],
                kpis_to_track=[
                    "שיעור שימור VIP",
                    "ממוצע הוצאה VIP לאורך זמן",
                    "NPS של לקוחות VIP"
                ]
            ))
        
        # Upsell opportunity for medium spenders
        if 'spending_segment' in self.df.columns:
            medium_pct = (self.df['spending_segment'] == 'Medium').mean() * 100
            if medium_pct > 20:
                medium_avg = self.df[self.df['spending_segment'] == 'Medium']['purchase_amount'].mean()
                high_avg = self.df[self.df['spending_segment'] == 'High']['purchase_amount'].mean()
                
                self.recommendations.append(Recommendation(
                    title="Upsell ללקוחות בינוניים",
                    description=f"{medium_pct:.0f}% מהלקוחות הם 'Medium' - הזדמנות להעלות אותם ל-High",
                    category="revenue",
                    priority="high",
                    effort="quick-win",
                    expected_impact=f"העלאה מ-₪{medium_avg:.0f} ל-₪{high_avg:.0f} בממוצע",
                    implementation_steps=[
                        "זיהוי לקוחות Medium עם פוטנציאל",
                        "המלצות מותאמות אישית במייל",
                        "הצעת Bundle deals",
                        "הנחות על רכישה שניה"
                    ],
                    kpis_to_track=[
                        "שיעור המרה מ-Medium ל-High",
                        "ממוצע הוצאה אחרי קמפיין Upsell"
                    ]
                ))
    
    def _analyze_customer_retention(self):
        """Generate retention recommendations."""
        
        if 'is_returning_customer' not in self.df.columns:
            return
        
        returning_rate = self.df['is_returning_customer'].mean() * 100
        
        if returning_rate < 40:
            if 'purchase_amount' in self.df.columns:
                returning_avg = self.df[self.df['is_returning_customer']]['purchase_amount'].mean()
                new_avg = self.df[~self.df['is_returning_customer']]['purchase_amount'].mean()
                value_diff = returning_avg - new_avg
                
                self.recommendations.append(Recommendation(
                    title="שיפור שימור לקוחות",
                    description=f"רק {returning_rate:.0f}% לקוחות חוזרים, אבל הם מוציאים ₪{value_diff:.0f} יותר!",
                    category="retention",
                    priority="critical",
                    effort="medium",
                    expected_impact=f"הגדלת חזרה ב-10% = הגדלת הכנסות משמעותית",
                    implementation_steps=[
                        "אימייל תזכורת אחרי 7 ימים מרכישה ראשונה",
                        "קופון לרכישה שניה",
                        "תוכנית נקודות/הנחות",
                        "סקר שביעות רצון לאחר רכישה ראשונה",
                        "רימרקטינג ברשתות חברתיות"
                    ],
                    kpis_to_track=[
                        "שיעור לקוחות חוזרים",
                        "זמן בין רכישות",
                        "Customer Lifetime Value"
                    ]
                ))
        else:
            # High retention - celebrate and protect
            self.recommendations.append(Recommendation(
                title="שמירה על שיעור לקוחות חוזרים גבוה",
                description=f"שיעור לקוחות חוזרים מצוין ({returning_rate:.0f}%)! צריך לשמר",
                category="retention",
                priority="medium",
                effort="long-term",
                expected_impact="שמירה על יתרון תחרותי",
                implementation_steps=[
                    "ניטור שביעות רצון מתמיד",
                    "זיהוי סימני נטישה מוקדמים",
                    "הפתעות ללקוחות ותיקים"
                ],
                kpis_to_track=[
                    "שיעור שימור חודשי",
                    "סיבות לנטישה"
                ]
            ))
    
    def _analyze_channel_optimization(self):
        """Generate channel-specific recommendations."""
        
        if 'device' not in self.df.columns or 'purchase_amount' not in self.df.columns:
            return
        
        device_stats = self.df.groupby('device').agg({
            'purchase_amount': ['mean', 'count']
        }).round(2)
        device_stats.columns = ['avg_amount', 'count']
        device_stats['revenue_share'] = device_stats['count'] * device_stats['avg_amount']
        device_stats['revenue_share'] = device_stats['revenue_share'] / device_stats['revenue_share'].sum() * 100
        
        # Mobile optimization
        if 'Mobile' in device_stats.index:
            mobile_share = device_stats.loc['Mobile', 'revenue_share']
            desktop_avg = device_stats.loc['Desktop', 'avg_amount'] if 'Desktop' in device_stats.index else device_stats['avg_amount'].mean()
            mobile_avg = device_stats.loc['Mobile', 'avg_amount']
            
            if mobile_avg < desktop_avg * 0.85:  # Mobile is significantly lower
                gap = desktop_avg - mobile_avg
                mobile_count = device_stats.loc['Mobile', 'count']
                potential = gap * mobile_count * 0.3  # Assume 30% improvement
                
                self.recommendations.append(Recommendation(
                    title="אופטימיזציה לנייד",
                    description=f"משתמשי Mobile מוציאים ₪{gap:.0f} פחות מ-Desktop",
                    category="channel",
                    priority="high",
                    effort="medium",
                    expected_impact=f"פוטנציאל הכנסה נוספת: ~₪{potential:,.0f}",
                    implementation_steps=[
                        "ביצוע Mobile UX Audit",
                        "שיפור מהירות טעינה",
                        "פישוט תהליך Checkout",
                        "כפתורים גדולים יותר",
                        "שמירת פרטי תשלום",
                        "בדיקת תאימות לכל הדפדפנים"
                    ],
                    kpis_to_track=[
                        "המרה במובייל",
                        "ממוצע עסקה במובייל",
                        "שיעור נטישה במובייל"
                    ]
                ))
    
    def _analyze_cart_abandonment(self):
        """Generate cart abandonment recommendations."""
        
        if 'cart_abandoned' not in self.df.columns:
            return
        
        abandonment_rate = self.df['cart_abandoned'].mean() * 100
        
        if abandonment_rate > 30:
            abandoned_count = self.df['cart_abandoned'].sum()
            if 'purchase_amount' in self.df.columns:
                avg_cart = self.df['purchase_amount'].mean()
                recovery_potential = avg_cart * abandoned_count * 0.25  # 25% recovery rate
                
                self.recommendations.append(Recommendation(
                    title="צמצום נטישת עגלות",
                    description=f"שיעור נטישה גבוה: {abandonment_rate:.0f}%",
                    category="conversion",
                    priority="critical",
                    effort="quick-win",
                    expected_impact=f"שחזור 25% מהעגלות = ~₪{recovery_potential:,.0f}",
                    implementation_steps=[
                        "שליחת אימייל תזכורת תוך שעה",
                        "הצעת הנחה קטנה (5-10%) בתזכורת",
                        "שמירת עגלה ל-7 ימים",
                        "Exit Intent Popup עם הצעה",
                        "פישוט תהליך התשלום",
                        "הצגת סימני אמון (SSL, אחריות)"
                    ],
                    kpis_to_track=[
                        "שיעור נטישת עגלה",
                        "שיעור שחזור אימייל",
                        "זמן לשחזור"
                    ]
                ))
                
                # Device-specific abandonment
                if 'device' in self.df.columns:
                    device_abandonment = self.df.groupby('device')['cart_abandoned'].mean() * 100
                    worst_device = device_abandonment.idxmax()
                    
                    if device_abandonment[worst_device] > abandonment_rate + 5:
                        self.recommendations.append(Recommendation(
                            title=f"תיקון חווית {worst_device}",
                            description=f"נטישה ב-{worst_device}: {device_abandonment[worst_device]:.0f}% (גבוה מהממוצע)",
                            category="conversion",
                            priority="high",
                            effort="medium",
                            expected_impact=f"הורדת נטישה ב-{worst_device} לממוצע",
                            implementation_steps=[
                                f"בדיקת UX ספציפית ל-{worst_device}",
                                "בדיקת זמני טעינה",
                                "בדיקת תהליך תשלום",
                                "A/B Testing לשינויים"
                            ],
                            kpis_to_track=[
                                f"שיעור נטישה ב-{worst_device}",
                                f"המרה ב-{worst_device}"
                            ]
                        ))
    
    def _analyze_time_optimization(self):
        """Generate time-based recommendations."""
        
        if 'hour' not in self.df.columns or 'purchase_amount' not in self.df.columns:
            return
        
        hourly_stats = self.df.groupby('hour').agg({
            'purchase_amount': ['mean', 'count']
        })
        hourly_stats.columns = ['avg_amount', 'count']
        
        peak_value_hour = hourly_stats['avg_amount'].idxmax()
        peak_volume_hour = hourly_stats['count'].idxmax()
        
        # Find low-value hours
        low_hours = hourly_stats[hourly_stats['avg_amount'] < hourly_stats['avg_amount'].quantile(0.25)].index.tolist()
        
        self.recommendations.append(Recommendation(
            title="אופטימיזציה לפי שעות",
            description=f"שעת שיא ערך: {peak_value_hour}:00, שעות חלשות: {low_hours}",
            category="timing",
            priority="medium",
            effort="quick-win",
            expected_impact="הגדלת המרות בשעות חלשות",
            implementation_steps=[
                f"פרסום מוגבר בשעות {peak_value_hour}:00-{peak_value_hour+2}:00",
                "מבצעי Flash לשעות חלשות",
                "התאמת שעות שליחת ניוזלטר",
                "A/B Testing לשעות שונות"
            ],
            kpis_to_track=[
                "המרה לפי שעה",
                "ממוצע עסקה לפי שעה",
                "ROI פרסום לפי שעה"
            ]
        ))
    
    def get_summary(self) -> str:
        """Generate recommendations summary."""
        if not self.recommendations:
            self.generate_recommendations()
        
        summary = "\n" + "=" * 60 + "\n"
        summary += "💡 המלצות לפעולה\n"
        summary += "=" * 60 + "\n\n"
        
        critical = [r for r in self.recommendations if r.priority == 'critical']
        high = [r for r in self.recommendations if r.priority == 'high']
        
        if critical:
            summary += "🔴 קריטי (לפעול מיד):\n"
            for r in critical:
                summary += f"\n   📌 {r.title}\n"
                summary += f"      {r.description}\n"
                summary += f"      צפי: {r.expected_impact}\n"
        
        if high:
            summary += "\n🟠 עדיפות גבוהה:\n"
            for r in high:
                summary += f"\n   📌 {r.title}\n"
                summary += f"      {r.description}\n"
        
        summary += "\n" + "=" * 60 + "\n"
        return summary
    
    def format_for_report(self) -> str:
        """Format recommendations for HTML report."""
        if not self.recommendations:
            self.generate_recommendations()
        
        html = "<div class='recommendations-container'>\n"
        
        for rec in self.recommendations:
            priority_class = rec.priority
            effort_badge = {'quick-win': '⚡', 'medium': '🔧', 'long-term': '🎯'}
            
            html += f"""
            <div class='recommendation-card {priority_class}'>
                <div class='rec-header'>
                    <h4>{rec.title}</h4>
                    <span class='effort-badge'>{effort_badge.get(rec.effort, '')} {rec.effort}</span>
                </div>
                <p class='description'>{rec.description}</p>
                <p class='impact'><strong>📈 Expected Impact:</strong> {rec.expected_impact}</p>
                <div class='steps'>
                    <strong>📋 Implementation:</strong>
                    <ol>
                        {''.join([f'<li>{step}</li>' for step in rec.implementation_steps])}
                    </ol>
                </div>
                <div class='kpis'>
                    <strong>📊 KPIs to Track:</strong>
                    <ul>
                        {''.join([f'<li>{kpi}</li>' for kpi in rec.kpis_to_track])}
                    </ul>
                </div>
            </div>
            """
        
        html += "</div>"
        return html


if __name__ == '__main__':
    # Quick test
    import os
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from src.data_loader import load_and_prepare_data
    from src.insights_engine import InsightsEngine
    
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'ecommerce_data.csv')
    
    if os.path.exists(data_path):
        df, _ = load_and_prepare_data(data_path)
        
        # Get insights first
        insights_engine = InsightsEngine(df)
        insights = insights_engine.generate_all_insights()
        
        # Generate recommendations
        rec_engine = RecommendationsEngine(df, insights)
        recommendations = rec_engine.generate_recommendations()
        
        print(rec_engine.get_summary())
    else:
        print("⚠️ Data file not found. Run generate_sample_data.py first.")
