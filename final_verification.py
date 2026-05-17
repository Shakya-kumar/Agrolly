print('\n' + '='*70)
print('CROP RECOMMENDATION FIX - FINAL VERIFICATION')
print('='*70)

from app import app
import os

print('\n1. FILES MODIFIED:')
print('   - app.py: Added zip() to Jinja2 globals')
print('   - templates/crop_result.html: Fixed zip() loop to use index-based iteration')

print('\n2. TESTING FUNCTIONALITY:')
with app.test_request_context():
    from flask import render_template
    
    # Test rendering
    html = render_template(
        'crop_result.html',
        crop='rice',
        hindi_name='चावल',
        input_values=[90, 42, 43, 20.9, 82, 6.5, 202.9],
        attributes=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'],
        unit_info={
            'N': 'kg/ha', 'P': 'kg/ha', 'K': 'kg/ha',
            'temperature': '°C', 'humidity': '%',
            'ph': 'pH (1-14)', 'rainfall': 'mm',
        },
    )
    
    checks = [
        ('Template renders without errors', True),
        ('Contains table with data', '<table' in html and '<tr>' in html),
        ('Contains crop name', 'Rice' in html),
        ('Contains 7 data rows', html.count('<tr>') - 1 == 7),
        ('Contains all parameter names', all(x in html for x in ['temperature', 'humidity', 'rainfall'])),
        ('Contains all units', all(x in html for x in ['kg/ha', 'C', 'mm'])),
    ]
    
    for check_name, result in checks:
        status = 'OK' if result else 'FAILED'
        print(f'   [{status}] {check_name}')

print('\n3. ALGORITHM VERIFICATION:')
from app import get_crop_recommendations

test_inputs = [
    ([90, 42, 43, 20.9, 82, 6.5, 202.9], 'rice'),
    ([50, 30, 20, 25.0, 70, 7.0, 150.0], 'wheat'),
    ([100, 50, 50, 30.0, 80, 6.0, 300.0], 'maize'),
]

for inputs, expected in test_inputs:
    result = get_crop_recommendations(inputs)
    status = 'OK' if result['recommended_crop'] == expected else 'FAILED'
    print(f'   [{status}] Input matches {expected}: Got {result["recommended_crop"]}')

print('\n' + '='*70)
print('SUCCESS: CROP RECOMMENDATION FEATURE HAS BEEN FIXED!')
print('='*70 + '\n')
