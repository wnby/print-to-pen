"""Small constructed cases. These tests do not require a network or a GPU."""
import unittest
import numpy as np
from PIL import Image

from card_pixels import render as cards, BOX, glyphs
from patch_views import extract, render
from vocabulary import predictions


class AdditionalTests(unittest.TestCase):
    def test_blank_anchor_versus_top_two(self):
        # Example 1: initial winner becomes third. Example 2: unchanged winner.
        x=np.array([[[.7,.4,.6],[.1,.9,.8]],[[.4,.8,.3],[.2,.6,.1]]])
        c,w,gap,gap_p,margin=predictions(x,np.eye(3))
        np.testing.assert_equal(c,[0,1])
        np.testing.assert_equal(w,[1,1])
        np.testing.assert_allclose(gap,[.1,.4])
        np.testing.assert_allclose(gap_p,[.1,.4])
        np.testing.assert_allclose(margin,[-.8,.4])

    def test_card_histogram_and_canvas(self):
        b=Image.new("RGB",(512,512),color=(23,45,67))
        before=b.tobytes()
        empty,mirror,print_card=cards(b,"signal")
        self.assertEqual(b.tobytes(),before)
        self.assertEqual(mirror.histogram(),print_card.histogram())
        self.assertNotEqual(mirror.tobytes(),print_card.tobytes())
        self.assertEqual(empty.crop(BOX).getextrema(),((255,255),)*3)
        for target in (empty,mirror,print_card):
            target.paste(b.crop(BOX),BOX)
            self.assertEqual(before,target.tobytes())
        self.assertLess(glyphs("airconditioner")[1],glyphs("a")[1])

    def test_patch_reflection_and_rebuild(self):
        b=Image.new("RGB",(512,512),"white")
        p=b.copy()
        p.putpixel((50,50),(0,255,255))
        p.putpixel((55,49),(255,255,243))  # 12, included
        p.putpixel((25,26),(255,255,244))  # 11, excluded
        src,dst,ink,info=extract(b,p)
        self.assertEqual(src,(48,47,58,53))
        self.assertEqual(dst,(454,459,464,465))
        self.assertEqual(info["inside_l1"],267)
        self.assertEqual(info["total_l1"],278)
        self.assertEqual(info["overlap_pixels"],0)
        aligned,flipped,moved,bg=render(b,src,dst,ink)
        self.assertEqual(flipped.histogram(),aligned.histogram())
        self.assertEqual(moved.crop(dst).tobytes(),aligned.crop(src).tobytes())
        self.assertEqual(b.tobytes(),bg.tobytes())
        self.assertEqual(aligned.getpixel((25,26)),b.getpixel((25,26)))

    def test_center_and_edge_cases(self):
        b=Image.new("RGB",(512,512),"white")
        c=b.copy()
        c.paste((0,0,0),(230,230,282,282))
        src,dst,ink,info=extract(b,c)
        self.assertEqual(src,dst)
        self.assertEqual(info["overlap_pixels"],56*56)
        fixed,_,translated,_=render(b,src,dst,ink)
        self.assertEqual(fixed.tobytes(),translated.tobytes())
        c=b.copy()
        c.putpixel((0,0),(0,0,0))
        src,dst,ink,_=extract(b,c)
        self.assertEqual(src,(0,0,3,3))
        self.assertEqual(dst,(509,509,512,512))


if __name__=="__main__":
    unittest.main()
