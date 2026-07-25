import csv

# Read the CSV file using raw reading to see what's there
with open('data/synthetic/events_with_attacks.csv', 'r') as f:
    reader = csv.reader(f)
    rows = list(reader)
    print(f'Total rows (including header): {len(rows)}')
    print(f'Header columns: {len(rows[0])}')
    print(f'Header: {rows[0][:5]}... (first 5)')
    print(f'Sample data rows:')
    for i, row in enumerate(rows[1:6]):
        print(f'  Row {i+1}: {len(row)} columns, timestamp={row[0]}, user_id={row[4] if len(row) > 4 else "NA"}')
