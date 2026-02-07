"""
Professional HTML Report Generator
==================================
Creates a beautiful, interactive HTML report with all analysis results.

The report includes:
- Executive summary
- Research questions
- Data overview
- Visualizations with context
- Key insights
- Actionable recommendations
"""

import os
import sys
from datetime import datetime
from typing import Dict, List, Optional

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


def generate_html_report(
    insights: List[Dict],
    recommendations: List,
    chart_paths: Dict[str, str],
    df_summary: Dict,
    output_path: str = None
) -> str:
    """
    Generate a professional HTML report.
    
    Parameters:
    -----------
    insights : List[Dict]
        List of insights from InsightsEngine
    recommendations : List
        List of Recommendation objects
    chart_paths : Dict[str, str]
        Mapping of chart names to file paths
    df_summary : Dict
        Summary statistics of the dataset
    output_path : str
        Where to save the report
        
    Returns:
    --------
    str
        Path to the generated report
    """
    
    if output_path is None:
        output_path = os.path.join(PROJECT_ROOT, 'outputs', 'analysis_report.html')
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Get current date
    report_date = datetime.now().strftime("%Y-%m-%d %H:%M")
    
    html = f"""<!DOCTYPE html>
<html lang="he" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>E-Commerce Analysis Report | דוח ניתוח נתונים</title>
    <style>
        :root {{
            --primary: #2563eb;
            --secondary: #7c3aed;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
            --dark: #1f2937;
            --light: #f3f4f6;
            --white: #ffffff;
        }}
        
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 2rem;
        }}
        
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: var(--white);
            border-radius: 20px;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.25);
            overflow: hidden;
        }}
        
        header {{
            background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
            color: var(--white);
            padding: 3rem;
            text-align: center;
        }}
        
        header h1 {{
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
        }}
        
        header .subtitle {{
            opacity: 0.9;
            font-size: 1.2rem;
        }}
        
        header .date {{
            margin-top: 1rem;
            opacity: 0.7;
            font-size: 0.9rem;
        }}
        
        section {{
            padding: 2rem 3rem;
            border-bottom: 1px solid var(--light);
        }}
        
        section:last-child {{
            border-bottom: none;
        }}
        
        h2 {{
            color: var(--dark);
            font-size: 1.8rem;
            margin-bottom: 1.5rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}
        
        h3 {{
            color: var(--primary);
            font-size: 1.3rem;
            margin: 1.5rem 0 1rem;
        }}
        
        .research-questions {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 1rem;
        }}
        
        .question-card {{
            background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
            color: var(--white);
            padding: 1.5rem;
            border-radius: 12px;
            transition: transform 0.3s ease;
        }}
        
        .question-card:hover {{
            transform: translateY(-5px);
        }}
        
        .question-card .number {{
            font-size: 2rem;
            font-weight: bold;
            opacity: 0.5;
        }}
        
        .question-card .text {{
            margin-top: 0.5rem;
            font-size: 1.1rem;
        }}
        
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 1rem;
            margin-top: 1rem;
        }}
        
        .stat-card {{
            background: var(--light);
            padding: 1.5rem;
            border-radius: 12px;
            text-align: center;
        }}
        
        .stat-card .value {{
            font-size: 2rem;
            font-weight: bold;
            color: var(--primary);
        }}
        
        .stat-card .label {{
            color: var(--dark);
            opacity: 0.7;
            margin-top: 0.5rem;
        }}
        
        .charts-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 2rem;
            margin-top: 1rem;
        }}
        
        .chart-card {{
            background: var(--light);
            padding: 1rem;
            border-radius: 12px;
        }}
        
        .chart-card img {{
            width: 100%;
            border-radius: 8px;
        }}
        
        .chart-card .caption {{
            text-align: center;
            margin-top: 0.5rem;
            color: var(--dark);
            opacity: 0.7;
        }}
        
        .insights-grid {{
            display: grid;
            gap: 1rem;
            margin-top: 1rem;
        }}
        
        .insight-card {{
            background: var(--light);
            padding: 1.5rem;
            border-radius: 12px;
            border-right: 4px solid var(--primary);
        }}
        
        .insight-card.high {{
            border-right-color: var(--danger);
            background: #fef2f2;
        }}
        
        .insight-card.medium {{
            border-right-color: var(--warning);
            background: #fffbeb;
        }}
        
        .insight-card h4 {{
            color: var(--dark);
            margin-bottom: 0.5rem;
        }}
        
        .insight-card .description {{
            margin-bottom: 0.5rem;
        }}
        
        .insight-card .evidence {{
            font-size: 0.9rem;
            color: #666;
        }}
        
        .insight-card .implication {{
            margin-top: 0.5rem;
            padding: 0.5rem;
            background: var(--white);
            border-radius: 8px;
            font-weight: 500;
        }}
        
        .recommendations-grid {{
            display: grid;
            gap: 1.5rem;
            margin-top: 1rem;
        }}
        
        .rec-card {{
            background: var(--white);
            border: 2px solid var(--light);
            padding: 1.5rem;
            border-radius: 12px;
        }}
        
        .rec-card.critical {{
            border-color: var(--danger);
        }}
        
        .rec-card.high {{
            border-color: var(--warning);
        }}
        
        .rec-card .header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 1rem;
        }}
        
        .rec-card h4 {{
            color: var(--dark);
        }}
        
        .rec-card .badge {{
            padding: 0.25rem 0.75rem;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: bold;
        }}
        
        .rec-card .badge.critical {{
            background: var(--danger);
            color: var(--white);
        }}
        
        .rec-card .badge.high {{
            background: var(--warning);
            color: var(--dark);
        }}
        
        .rec-card .badge.medium {{
            background: var(--success);
            color: var(--white);
        }}
        
        .rec-card .impact {{
            background: var(--light);
            padding: 1rem;
            border-radius: 8px;
            margin: 1rem 0;
        }}
        
        .rec-card ol {{
            margin: 1rem 1.5rem;
        }}
        
        .rec-card li {{
            margin: 0.5rem 0;
        }}
        
        footer {{
            background: var(--dark);
            color: var(--white);
            padding: 2rem;
            text-align: center;
        }}
        
        footer p {{
            opacity: 0.7;
        }}
        
        @media (max-width: 768px) {{
            body {{
                padding: 1rem;
            }}
            
            section {{
                padding: 1.5rem;
            }}
            
            .charts-grid {{
                grid-template-columns: 1fr;
            }}
            
            header h1 {{
                font-size: 1.8rem;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>📊 E-Commerce Customer Behavior Analysis</h1>
            <p class="subtitle">ניתוח התנהגות לקוחות ב-E-Commerce</p>
            <p class="date">Generated: {report_date}</p>
        </header>
        
        <section id="research-questions">
            <h2>🎯 Research Questions | שאלות המחקר</h2>
            <div class="research-questions">
                <div class="question-card">
                    <div class="number">1</div>
                    <div class="text">מה משפיע על סכום הרכישה?</div>
                </div>
                <div class="question-card">
                    <div class="number">2</div>
                    <div class="text">מתי הלקוחות קונים?</div>
                </div>
                <div class="question-card">
                    <div class="number">3</div>
                    <div class="text">מי הלקוחות הכי רווחיים?</div>
                </div>
                <div class="question-card">
                    <div class="number">4</div>
                    <div class="text">מה מנבא נטישת עגלה?</div>
                </div>
            </div>
        </section>
        
        <section id="executive-summary">
            <h2>📋 Executive Summary | סיכום מנהלים</h2>
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="value">{df_summary.get('total_records', 'N/A'):,}</div>
                    <div class="label">Total Transactions</div>
                </div>
                <div class="stat-card">
                    <div class="value">₪{df_summary.get('total_revenue', 0):,.0f}</div>
                    <div class="label">Total Revenue</div>
                </div>
                <div class="stat-card">
                    <div class="value">₪{df_summary.get('avg_purchase', 0):.0f}</div>
                    <div class="label">Avg. Purchase</div>
                </div>
                <div class="stat-card">
                    <div class="value">{df_summary.get('completion_rate', 0):.0f}%</div>
                    <div class="label">Completion Rate</div>
                </div>
            </div>
        </section>
        
        <section id="visualizations">
            <h2>📈 Data Visualizations | גרפים וניתוחים</h2>
            <div class="charts-grid">
"""
    
    # Add charts
    for name, path in chart_paths.items():
        if os.path.exists(path):
            # Use relative path for HTML
            rel_path = os.path.basename(path)
            caption = name.replace('_', ' ').title()
            html += f"""
                <div class="chart-card">
                    <img src="{rel_path}" alt="{caption}">
                    <p class="caption">{caption}</p>
                </div>
"""
    
    html += """
            </div>
        </section>
        
        <section id="insights">
            <h2>🔍 Key Insights | תובנות מרכזיות</h2>
            <div class="insights-grid">
"""
    
    # Add insights
    for insight in insights[:10]:  # Top 10 insights
        priority_class = 'high' if insight['priority'] >= 8 else 'medium' if insight['priority'] >= 5 else ''
        html += f"""
                <div class="insight-card {priority_class}">
                    <h4>{insight['title']}</h4>
                    <p class="description">{insight['description']}</p>
                    <p class="evidence"><strong>Evidence:</strong> {insight['evidence']}</p>
                    <p class="implication">💡 {insight['implication']}</p>
                </div>
"""
    
    html += """
            </div>
        </section>
        
        <section id="recommendations">
            <h2>💡 Recommendations | המלצות לפעולה</h2>
            <div class="recommendations-grid">
"""
    
    # Add recommendations
    for rec in recommendations:
        priority_class = rec.priority
        html += f"""
                <div class="rec-card {priority_class}">
                    <div class="header">
                        <h4>{rec.title}</h4>
                        <span class="badge {priority_class}">{rec.priority.upper()}</span>
                    </div>
                    <p>{rec.description}</p>
                    <div class="impact">
                        <strong>📈 Expected Impact:</strong> {rec.expected_impact}
                    </div>
                    <h5>Implementation Steps:</h5>
                    <ol>
                        {''.join([f'<li>{step}</li>' for step in rec.implementation_steps])}
                    </ol>
                </div>
"""
    
    html += """
            </div>
        </section>
        
        <footer>
            <h3>📊 E-Commerce Customer Behavior Analysis</h3>
            <p>Professional EDA Project | Portfolio Demonstration</p>
            <br>
            <p><em>"The goal wasn't just to analyze data, but to understand what decisions can be made from it."</em></p>
        </footer>
    </div>
</body>
</html>
"""
    
    # Save report
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"\n✅ Report generated: {output_path}")
    return output_path


def main():
    """Generate report from analysis results."""
    
    print("\n" + "=" * 60)
    print("📄 GENERATING PROFESSIONAL REPORT")
    print("=" * 60)
    
    # Run analysis first
    from main import run_analysis
    results = run_analysis()
    
    # Prepare summary
    df = results['data']
    df_summary = {
        'total_records': len(df),
        'total_revenue': df['purchase_amount'].sum() if 'purchase_amount' in df.columns else 0,
        'avg_purchase': df['purchase_amount'].mean() if 'purchase_amount' in df.columns else 0,
        'completion_rate': df['purchase_completed'].mean() * 100 if 'purchase_completed' in df.columns else 0
    }
    
    # Generate report
    report_path = generate_html_report(
        insights=results['insights'],
        recommendations=results['recommendations'],
        chart_paths=results['charts'],
        df_summary=df_summary
    )
    
    print(f"\n🎉 Report ready!")
    print(f"   Open in browser: {report_path}")
    
    return report_path


if __name__ == '__main__':
    main()
