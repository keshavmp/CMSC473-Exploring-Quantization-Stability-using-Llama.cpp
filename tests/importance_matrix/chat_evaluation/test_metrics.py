# Check chat benchmark metric selection.
# Run with python -m pytest tests/importance_matrix/chat_evaluation/test_metrics.py.

import unittest
from src.importance_matrix.chat_evaluation.metrics import extract

class MetricsTests(unittest.TestCase):
 def test_correct_keys_not_sample_len(self):
  raw={
   'gsm8k':{'sample_len':2,'exact_match,strict-match':0.0,'exact_match,flexible-extract':0.5},
   'ifeval':{'sample_len':2,'prompt_level_strict_acc,none':0.5},
   'mmlu_college_computer_science_generative':{'sample_len':2,'exact_match,get_response':0.0},
  }
  val=extract(raw)
  self.assertEqual(val['gsm8k_strict'],0)
  self.assertEqual(val['gsm8k_flexible'],50)
  self.assertEqual(val['ifeval_strict'],50)
  self.assertEqual(val['mmlu_generative'],0)
 def test_out_of_range_fails(self):
  with self.assertRaises(ValueError):extract({'gsm8k':{'exact_match,strict-match':2}})


if __name__=='__main__':unittest.main()
