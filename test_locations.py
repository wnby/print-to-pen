"""Small negative controls for both manuscript and source changes."""
import json
from pathlib import Path
import tempfile
import unittest

import verify_locations as v


class LocationChecks(unittest.TestCase):
    def setUp(self):
        self.data=json.loads((v.PAPER/"source_locations.json").read_bytes())
        self.bib,self.calls=v.contexts()

    def check(self):
        return v.check_manifest(self.data,self.bib,self.calls)

    def test_manifest(self):
        self.assertEqual(sum(map(len,self.check().values())),52)

    def test_changed_claim(self):
        self.calls[0]["context"]+=" Stronger claim."
        with self.assertRaisesRegex(ValueError,"earlier manuscript"):
            self.check()

    def test_wrong_paper(self):
        self.data["uses"][0]["locations"][0]["doc"]="owen"
        with self.assertRaises(ValueError):
            self.check()

    def test_missing_author(self):
        with self.assertRaisesRegex(ValueError,"Author or order"):
            v.title_page("example","  title = {Example},\n  author = {Tan, Foo and Foo, Tan},","Example Foo Tan")

    def test_line_range(self):
        pointer={"doc":"example","terms":["abc"],"lines":[2,2]}
        v.check_text("123\nabc",pointer)
        with self.assertRaisesRegex(ValueError,"Locator mismatch"):
            v.check_text("abc\n123",pointer)

    def test_different_edition(self):
        with tempfile.TemporaryDirectory() as cwd:
            path=Path(cwd)
            (path/"clip.pdf").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError,"Different edition"):
                v.read_source(self.data["sources"]["clip"],"clip",path,False)

    def test_escaped_address(self):
        self.data["sources"]["clip"]["url"]="file:///missing.pdf"
        with self.assertRaises(ValueError):
            self.check()


if __name__=="__main__":
    unittest.main()
