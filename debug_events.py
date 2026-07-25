import csv

# Read the events.csv file
with open('data/synthetic/events.csv', 'r') as f:
    reader = csv.reader(f)
    rows = list(reader)
    print(f'Total rows (including header): {len(rows)}')
    print(f'Header columns: {len(rows[0])}')
    print(f'Header: {rows[0][:10]}... (first 10)')
    print(f'Sample data rows:')
    for i, row in enumerate(rows[1:3]):
        print(f'  Row {i+1}: {len(row)} columns')
        print(f'    Full row: {row}')
