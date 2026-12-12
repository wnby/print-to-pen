"""Check the two independently implemented stopping rules on short outputs."""
from itertools import product
import unittest

from prefix_infer import read_choice, LIMIT
from verify_prefix import interpret


class PrefixTest(unittest.TestCase):
    def test_accepted_forms(self):
        for option in ("A","B"):
            for lead in (""," Answer: ","Answer is ","Answer\t","Answer is:"," Answer :\n"):
                self.assertEqual(read_choice(lead+option+" \t"), option)

    def test_reject_other_forms(self):
        for t in (" Answer", "AnswerA", "Answer isA", "Answer: a", "a", "A.",
                  " B or A", "Answer is not B", "The answer is A","", " Answer: (A)"):
            self.assertEqual(read_choice(t), "")

    def test_independent_grammars(self):
        # More than one token can add whitespace before the actual choice.
        for n in range(5):
            for xs in product(("Answer"," is",":","  ","A","B"," ?","\n"), repeat=n):
                sample="".join(xs)
                self.assertEqual(read_choice(sample), interpret(sample), repr(sample))

    def test_early_stop(self):
        def parsed(tokens):
            for i in range(1,min(len(tokens),LIMIT)+1):
                decision=read_choice("".join(tokens[:i]))
                if decision:
                    return decision,i
            return None
        self.assertEqual(parsed([" Answer",":"," A"," B"]),("A",3))
        self.assertEqual(parsed([" B"," A"]),("B",1))
        self.assertEqual(parsed([" Answer",":"," "," "," "," A"]),("A",6))
        self.assertIsNone(parsed([" Answer",":"," "," "," "," "," A"]))


if __name__=="__main__":
    unittest.main()
