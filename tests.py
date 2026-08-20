from pathlib import Path
import pandas as pd
from pipeline import run

BASE = Path(__file__).parent
OUT = BASE / 'test_outputs'

L1_MESSAGES = Path(r'D:\kastack_ai_ml_assignment\messages.csv')

c, e, s = run(L1_MESSAGES, OUT)

assert len(c) == 900
assert c.message_id.is_unique

assert set(c.predicted_category.unique()) == {
    'Action Required',
    'Meeting or Event',
    'Personal Information',
    'General Information',
    'Promotional',
    'Sensitive Information'
}

assert len(s) == 110
assert len(e) == 400

assert not s.masked_text.str.contains(
    r'BlueRiver|482193|tok_demo|006418|4111|ID-7842|Lake View|98765',
    case=False,
    regex=True
).any()

print('PASS: 900 classifications')
print('PASS: 400 tasks/events')
print('PASS: 110 sensitive messages detected')
print('PASS: sensitive values are masked')