import io
import unittest
from fractions import Fraction
from itertools import product

import numpy as np
from PIL import Image, ImageDraw

from fit_pixels import fit_patch, rectangle
from verify_fit_pixels import fitted
from writer_pixels import cards


class RenderTests(unittest.TestCase):
    def test_rectangles(self):
        for a,b,w,h in product(range(1,13),repeat=4):
            l,t,r,d=rectangle((a,b),(7,11,w+7,h+11))
            s=min(Fraction(w,a),Fraction(h,b))
            self.assertEqual((r-l,d-t),tuple(max(1,int(x*s+Fraction(1,2))) for x in (a,b)))
            self.assertTrue(l>=7 and t>=11 and r<=7+w and d<=11+h)
            self.assertTrue((r-l==w) or (d-t==h))
            self.assertIn(w+7-r-(l-7),(0,1))
            self.assertIn(h+11-d-(t-11),(0,1))

    def test_half_and_invalid(self):
        self.assertEqual(rectangle((2,1),(0,0,5,5)),(0,1,5,4))
        self.assertEqual(rectangle((1,2),(0,0,5,5)),(1,0,4,5))
        with self.assertRaises(ValueError):
            rectangle((0,1),(0,0,5,5))

    def test_independent_raster(self):
        for a,b in ((90,42),(61,17),(5,71),(20,21),(60,2)):
            img=Image.new("RGB",(a+10,b+10),"white")
            ImageDraw.Draw(img).rectangle((5,5,a+4,b+4),fill=(10,12,110))
            buf=io.BytesIO()
            img.save(buf,format="TIFF")
            for word in ("paper","Squares","transistors"):
                card,meta=fit_patch(buf.getvalue(),word)
                arr,fields=fitted(buf.getvalue(),word)
                self.assertEqual(meta,fields)
                self.assertTrue(np.array_equal(arr,np.array(card)))

    def test_equal_box(self):
        x,y,m,n=cards("paper")[2]
        im=Image.new("L",(m-x+10,n-y+10),255)
        ImageDraw.Draw(im).rectangle((5,5,m-x+4,n-y+4),fill=15)
        buf=io.BytesIO()
        im.save(buf,format="TIFF")
        _,meta=fit_patch(buf.getvalue(),"paper")
        self.assertEqual((meta["stretch"],meta["area_fraction"],meta["identical"]),(1.,1.,1))


if __name__=="__main__":
    unittest.main()
