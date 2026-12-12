"""Check the priority boundary, interval reader and fixed image transform."""
import io
import math
import unittest
import zipfile

from writer_policy import assign
from writer_sources import blocks, unpack_member


class TestIssuance(unittest.TestCase):
    def test_eligibility_ties_and_equal_labels(self):
        rows = [dict(b=b,p=p) for b,p in ((0,-1),(-1,-2),(.1,.1),(.7,-.6),(.6,-.6),
                                          (.2,-.6),(.3,-.2),(.1,0))]
        out = assign(rows)
        self.assertEqual([r["n"] for r in out],[6]*8)
        self.assertEqual([r["k"] for r in out],[2]*8)
        for key in ("print","blank","flag","tier"):
            self.assertEqual([r[key+"_rank"] for r in out[:2]],["",""])
            self.assertTrue(math.isclose(sum(r[key+"_weight"] for r in out),2))
        self.assertEqual([r["blank_weight"] for r in out],[0,0,1,0,0,0,0,1])
        self.assertEqual([r["print_weight"] for r in out],[0,0,0,2/3,2/3,2/3,0,0])
        self.assertEqual([r["flag_weight"] for r in out],[0,0,0,.5,.5,.5,.5,0])
        self.assertEqual([r["tier_weight"] for r in out],[0,0,0,0,0,1,1,0])

    def test_no_flags(self):
        out=assign([dict(b=float(x),p=.2) for x in range(1,6)])
        self.assertEqual([r["flag_weight"] for r in out],[.2]*5)
        self.assertEqual([r["tier_weight"] for r in out],[1,0,0,0,0])

    def test_zip_region(self):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,mode="w",compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("crop.tif",b"sample pixels")
            meta=z.getinfo("crop.tif")
        row=dict(member=meta.filename,size=meta.file_size,crc32=f"{meta.CRC:08x}",
                 packed=meta.compress_size)
        raw=buf.getvalue()[:30+len(meta.filename)+meta.compress_size]
        self.assertEqual(unpack_member(raw,row),b"sample pixels")
        with self.assertRaises(ValueError):
            unpack_member(raw,dict(row,crc32="ffff1234"))
        with self.assertRaises(ValueError):
            unpack_member(raw[:-1],row)

    def test_coalescing(self):
        source = [dict(offset=i,length=100) for i in (500,0,4000000,3000000)]
        self.assertEqual([(a,b,len(c)) for a,b,c in blocks(source)],
                         [(0,600,2),(3000000,3000100,1),(4000000,4000100,1)])


class TestImage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import writer_pixels
            from PIL import Image
        except ImportError:
            raise unittest.SkipTest("Install the analysis dependencies for pixel tests")
        cls.Image, cls.api = Image,writer_pixels

    def test_mass_trim_and_floor_quantile(self):
        self.assertEqual(self.api.extent([0,1,398,1,0]),(2,3))
        self.assertEqual(self.api.extent([1,397,1]),(0,3))
        self.assertEqual(self.api.order_stat([3,0,2],2),0)
        self.assertEqual(self.api.order_stat([3,0,2],3),2)
        with self.assertRaises(ValueError):
            self.api.extent([0,0])

    def test_compare_patches_without_word_scans(self):
        from PIL import ImageChops
        self.api.validate_font()
        im=self.Image.new("L",(140,55),246)
        im.paste(32,(15,10,24,40))
        im.paste(32,(111,11,118,40))
        buf=io.BytesIO()
        im.save(buf,"TIFF")
        patch,q=self.api.ink_patch(buf.getvalue(),"paper")
        self.assertEqual([q[k] for k in ("q01","q90","x0","x1","y0","y1")],[32,246,15,118,10,40])
        blank,printed,rect=self.api.cards("paper")
        self.assertEqual(ImageChops.difference(patch,blank).getbbox(), rect)
        self.assertNotEqual(printed.tobytes(),patch.tobytes())
        im=self.Image.new("RGB",(512,512),"gray")
        masked,word=self.api.endpoints(im,"paper")
        for check in (masked,word,self.api.mount(im,patch)):
            self.assertEqual(ImageChops.difference(check,im).getbbox(),self.api.BOX)


if __name__=="__main__":
    unittest.main()
