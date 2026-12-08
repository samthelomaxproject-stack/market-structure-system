import unittest
from model import classify
class Test(unittest.TestCase):
 def test_mirrored(self):
  for trend,q in [('bearish',1),('bullish',-1)]:
   self.assertEqual(classify({'240':{'trend':trend}},dict(close=100,high=101,low=99,upper=102,lower=98),dict(close=100+3*q))[0],'supported')
 def test_with_macro(self):
  self.assertEqual(classify({'day':{'trend':'bullish'}},dict(close=100,high=101,low=99),dict(close=103))[0],'unsupported')
 def test_inside(self):
  self.assertEqual(classify({'day':{'trend':'bullish'}},dict(close=100,high=101,low=99),dict(close=99.5),[('level',99.8)])[0],'unsupported')
 def test_level_without_band(self):
  self.assertEqual(classify({'week':{'trend':'bearish'}},dict(close=100,high=101,low=99),dict(close=103),[('prior level',102)])[0],'supported')
 def test_missing_previous(self):
  self.assertEqual(classify({'week':{'trend':'bearish'}},None,dict(close=103))[0],'uncertain')
 def test_conflict(self):
  self.assertEqual(classify({'week':{'trend':'bearish'},'240':{'trend':'bullish'}},None,None)[0],'uncertain')
 def test_mixed_is_not_conflict(self):
  self.assertEqual(classify({'day':{'trend':'neutral'},'240':{'trend':'bullish'}},dict(close=10,low=8),dict(close=9))[0],'unsupported')
 def test_already_beyond_band(self):
  self.assertEqual(classify({'day':{'trend':'bearish'}},dict(close=104,high=105,upper=103),dict(close=106))[0],'unsupported')
