import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)


def generate_ecommerce_data(n_records: int = 1500) -> pd.DataFrame:

    locations = ['Tel Aviv', 'Jerusalem', 'Haifa', 'Beer Sheva', 'Netanya', 
                 'Rishon Lezion', 'Petah Tikva', 'Ashdod', 'Eilat', 'Other']
    location_weights = [0.25, 0.15, 0.12, 0.08, 0.07, 0.08, 0.07, 0.06, 0.04, 0.08]
    
    devices = ['Mobile', 'Desktop', 'Tablet']
    device_weights = [0.55, 0.35, 0.10]
    
    categories = ['Electronics', 'Fashion', 'Home & Garden', 'Sports', 'Beauty', 'Books']
    category_weights = [0.25, 0.22, 0.18, 0.15, 0.12, 0.08]
    
    payment_methods = ['Credit Card', 'PayPal', 'Apple Pay', 'Google Pay', 'Bit']
    payment_weights = [0.40, 0.20, 0.15, 0.15, 0.10]

    data = {
        'transaction_id': [f'TXN_{i:06d}' for i in range(1, n_records + 1)],
        'customer_id': [f'CUST_{random.randint(1, n_records // 3):05d}' for _ in range(n_records)],
        'age': np.clip(np.random.normal(35, 12, n_records).astype(int), 18, 75),
        'gender': np.random.choice(['Male', 'Female', 'Other'], n_records, p=[0.48, 0.50, 0.02]),
        'location': np.random.choice(locations, n_records, p=location_weights),
        'device': np.random.choice(devices, n_records, p=device_weights),
        'category': np.random.choice(categories, n_records, p=category_weights),
        'payment_method': np.random.choice(payment_methods, n_records, p=payment_weights),
    }

    df = pd.DataFrame(data)

    category_base = {
        'Electronics': 800, 'Fashion': 200, 'Home & Garden': 350,
        'Sports': 250, 'Beauty': 150, 'Books': 80
    }
    
    df['base_amount'] = df['category'].map(category_base)

    age_factor = 1 + 0.3 * np.exp(-((df['age'] - 42) ** 2) / 200)

    device_factor = df['device'].map({'Desktop': 1.2, 'Mobile': 1.0, 'Tablet': 0.9})

    location_factor = df['location'].map({
        'Tel Aviv': 1.3, 'Jerusalem': 1.1, 'Haifa': 1.15, 'Beer Sheva': 0.95,
        'Netanya': 1.05, 'Rishon LeZion': 1.1, 'Petah Tikva': 1.0, 
        'Ashdod': 0.9, 'Eilat': 1.2, 'Other': 0.85
    })

    noise = np.random.lognormal(0, 0.3, n_records)
    df['purchase_amount'] = (df['base_amount'] * age_factor * device_factor * location_factor * noise).round(2)
    df['purchase_amount'] = np.clip(df['purchase_amount'], 20, 5000)

    end_date = datetime.now()
    start_date = end_date - timedelta(days=180)
    
    timestamps = []
    for _ in range(n_records):
        random_days = random.randint(0, 180)
        base_date = start_date + timedelta(days=random_days)

        hour_weights = [0.01, 0.005, 0.005, 0.005, 0.005, 0.01,  # 00-05
                        0.02, 0.03, 0.04, 0.05, 0.06, 0.07,       # 06-11
                        0.06, 0.05, 0.05, 0.05, 0.06, 0.07,       # 12-17
                        0.08, 0.09, 0.10, 0.10, 0.08, 0.05]       # 18-23
        hour_weights = [w / sum(hour_weights) for w in hour_weights]
        hour = np.random.choice(range(24), p=hour_weights)
        minute = random.randint(0, 59)
        
        timestamps.append(base_date.replace(hour=hour, minute=minute))
    
    df['timestamp'] = timestamps
    df['hour'] = df['timestamp'].apply(lambda x: x.hour)
    df['day_of_week'] = df['timestamp'].apply(lambda x: x.strftime('%A'))
    df['is_weekend'] = df['day_of_week'].isin(['Saturday', 'Sunday'])

    df['session_duration_minutes'] = np.clip(
        np.random.exponential(8, n_records) + 2, 1, 60
    ).round(1)
    
    df['pages_viewed'] = np.clip(
        np.random.poisson(5, n_records) + 1, 1, 30
    )

    abandonment_prob = (
        0.3 +
        0.15 * (df['device'] == 'Mobile').astype(int) -
        0.1 * (df['session_duration_minutes'] > 10).astype(int) +
        0.05 * (df['purchase_amount'] > df['purchase_amount'].median()).astype(int)
    )
    abandonment_prob = np.clip(abandonment_prob, 0.1, 0.7)
    df['cart_abandoned'] = np.random.random(n_records) < abandonment_prob

    df['purchase_completed'] = ~df['cart_abandoned']

    customer_counts = df.groupby('customer_id').size()
    df['is_returning_customer'] = df['customer_id'].map(lambda x: customer_counts.get(x, 1) > 1)

    df['discount_percent'] = np.where(
        np.random.random(n_records) < 0.3,
        np.random.choice([5, 10, 15, 20, 25], n_records),
        0
    )
    df['satisfaction_score'] = np.where(
        df['purchase_completed'],
        np.clip(np.random.normal(4.0, 0.8, n_records).round(1), 1, 5),
        np.nan
    )

    df = df.drop(columns=['base_amount'])

    columns_order = [
        'transaction_id', 'customer_id', 'timestamp', 'hour', 'day_of_week', 'is_weekend',
        'age', 'gender', 'location', 'device', 'category', 'payment_method',
        'purchase_amount', 'discount_percent', 'session_duration_minutes', 'pages_viewed',
        'cart_abandoned', 'purchase_completed', 'is_returning_customer', 'satisfaction_score'
    ]
    df = df[columns_order]
    
    return df


def main():
    print("=" * 60)
    print("E-Commerce Sample Data Generator")
    print("=" * 60)

    print("\n[*] Generating 1,500 realistic e-commerce records...")
    df = generate_ecommerce_data(1500)

    data_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(data_dir, 'ecommerce_data.csv')

    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"[OK] Data saved to: {output_path}")

    print("\n[+] Data Summary:")
    print(f"   Total records: {len(df):,}")
    print(f"   Unique customers: {df['customer_id'].nunique():,}")
    print(f"   Date range: {df['timestamp'].min().date()} to {df['timestamp'].max().date()}")
    print(f"   Purchase amount: {df['purchase_amount'].min():.0f} - {df['purchase_amount'].max():.0f}")
    print(f"   Average purchase: {df['purchase_amount'].mean():.2f}")
    print(f"   Completion rate: {df['purchase_completed'].mean() * 100:.1f}%")
    print(f"   Returning customers: {df['is_returning_customer'].mean() * 100:.1f}%")
    
    print("\n[*] Columns generated:")
    for col in df.columns:
        print(f"   - {col}")
    
    print("\n" + "=" * 60)
    print("Data generation complete! Ready for analysis.")
    print("=" * 60)
    

if __name__ == '__main__':
    main()




