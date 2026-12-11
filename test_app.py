import io
import unittest
from unittest.mock import patch
from app import app

class AppTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_ui(self):
        r = self.client.get('/')
        self.assertEqual(r.status_code, 200)
        self.assertIn(b'Analyze photo', r.data)
        self.assertIn("default-src 'self'", r.headers['Content-Security-Policy'])

    def test_missing_and_invalid_upload(self):
        self.assertEqual(self.client.post('/api/inspect').status_code, 400)
        r = self.client.post('/api/inspect', data={'photo': (io.BytesIO(b'invalid'), 'fake.png')})
        self.assertEqual(r.status_code, 400)
        self.assertIn('decoded', r.json['error'])

    def test_real_sample_empty_findings_export(self):
        with patch('app.model', object()), patch('app.person_model', object()), patch('app.predict', return_value=[]):
            r = self.client.post('/api/inspect', data={'sample':'helmet_example'})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json['findings'], [])
        self.assertTrue(r.json['annotated'].startswith('data:image/png;base64,'))
        self.assertEqual(r.json['csv'].strip(), 'Label,Confidence,X1,Y1,X2,Y2')

if __name__ == '__main__':
    unittest.main()
