"""Controls for numerical comparison of the independent CPU measurements."""
from fractions import Fraction
import unittest
from verify_writer_cpu import classify,policy,RULES


class Repeat(unittest.TestCase):
    def test_zero_is_separate(self):
        self.assertEqual([classify(x) for x in (-1e-20,0.0,1e-20)],[-1,0,1])

    def test_ranking_can_move_without_a_list_change(self):
        data={i:(i+1,i) for i in range(6)}
        changed={**data,3:(4,4),4:(5,3)}
        r=policy(data,"print")
        s=policy(changed,"print")
        self.assertEqual(r[:2],(6,2))
        self.assertNotEqual(r[2],s[2])
        self.assertTrue(all(r[2][i][1]==s[2][i][1] for i in data))

    def test_eligibility_and_ties(self):
        rows={1:(0,-1),2:(.1,-.5),3:(.2,-.5),4:(-.01,-.6)}
        for name in RULES:
            n,k,ranks=policy(rows,name)
            self.assertEqual((n,k),(2,1))
            self.assertEqual(ranks[1],(None,Fraction(0)))
            self.assertEqual(ranks[2],(1,Fraction(1,2) if name in ("print","flag") else Fraction(1)))

    def test_flag_and_tier(self):
        rows={1:(.3,0),2:(.6,-.1),3:(.4,-.01)}
        self.assertEqual(policy(rows,"flag")[2][2],(1,Fraction(1,2)))
        self.assertEqual(policy(rows,"tier")[2][2],(2,Fraction(0)))
        self.assertEqual(policy(rows,"tier")[2][1],(3,Fraction(0)))
        self.assertEqual(policy(rows,"blank")[2][1],(1,Fraction(1)))


if __name__=="__main__":
    unittest.main()
