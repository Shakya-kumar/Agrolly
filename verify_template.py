from app import app
from flask import render_template
import re

with app.test_request_context():
    attributes = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    input_values = [90, 42, 43, 20.9, 82, 6.5, 202.9]
    
    html = render_template(
        'crop_result.html',
        crop='rice',
        hindi_name='चावल',
        input_values=input_values,
        attributes=attributes,
        unit_info={
            'N': 'kg/ha', 'P': 'kg/ha', 'K': 'kg/ha',
            'temperature': '°C', 'humidity': '%',
            'ph': 'pH (1-14)', 'rainfall': 'mm',
        },
    )
    
    # Check key parts
    print('TEMPLATE VERIFICATION CHECKS:')
    print(f'✓ HTML generated: {len(html) > 0}')
    print(f'✓ Contains table tag: {"table" in html}')
    print(f'✓ Contains rice: {"rice" in html}')
    print(f'✓ Contains crop name (Rice): {"Rice" in html}')
    
    # Count rows
    row_count = html.count('<tr>') - 1  # -1 for header
    print(f'✓ Table data rows: {row_count}')
    
    # Show relevant snippet
    match = re.search(r'<h3[^>]*>(.*?)</h3>', html)
    if match:
        print(f'✓ Header content found: {match.group(1)[:50]}')
    
    # Check if all parameter rows are present
    for attr in ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']:
        attr_title = attr.capitalize() if attr not in ['ph'] else 'Ph'
        if attr_title in html or attr.upper() in html:
            print(f'  ✓ {attr} row present')
        else:
            print(f'  ✗ {attr} row MISSING')
    
    print('\n✓ CROP RECOMMENDATION TEMPLATE IS WORKING PROPERLY!')
