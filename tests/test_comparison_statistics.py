import unittest
from loop_spec.comparison.statistics import paired_summary


class PairedStatisticsTest(unittest.TestCase):
    def rows(self):
        return [dict(request_id=str(i), token_ids=[1,2,3], decode_tokens=2,
                     total_wall_ms=12+i, decode_wall_ms=8+i, decode_device_ms=6+i)
                for i in range(4)]

    def test_mismatch_forbids_any_speedup(self):
        a, b = self.rows(), self.rows()
        b[0]['token_ids']=[1,5,3]
        result=paired_summary(a,b,samples=40)
        self.assertFalse(result['eligible_for_speed_comparison'])
        self.assertEqual(result['divergences'][0]['first_mismatch'],1)
        self.assertFalse(any(k.endswith('_speedup') for k in result))

    def test_pair_by_request_not_input_order(self):
        a, b = self.rows(), list(reversed(self.rows()))
        for row in b:
            for key in ('total_wall_ms','decode_wall_ms','decode_device_ms'):
                row[key]/=2
        result=paired_summary(a,b,samples=40)
        self.assertEqual(result['decode_wall_ms_speedup']['estimate'],2)
        self.assertEqual(result['decode_wall_ms_speedup']['ci95'],[2,2])

    def test_duplicate_or_missing_request_is_rejected(self):
        with self.assertRaises(ValueError):
            paired_summary(self.rows(),self.rows()[:-1])
        with self.assertRaises(ValueError):
            paired_summary(self.rows(),self.rows()+[self.rows()[0]])


if __name__=='__main__':
    unittest.main()
