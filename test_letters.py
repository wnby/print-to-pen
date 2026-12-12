import unittest
from PIL import Image
from letter_tiles import carrier, make, render


class TestLetters(unittest.TestCase):
    def test_carrier_odd(self):
        self.assertEqual(carrier("DVD",(12,8,83,27)),(13,8,82,27))
        self.assertEqual(carrier("signal",(0,0,17,22)),(2,0,14,22))

    def test_contrast_and_palindrome(self):
        for z in (0,127,128,255):
            blank=Image.new("RGB",(512,512),(z,z,z))
            rect,edits,info=make(blank,"DVD",(144,137,210,190))
            self.assertEqual(info["white"],int(z<128))
            self.assertEqual(info["palindrome"],1)
            self.assertEqual(edits[0].tobytes(),edits[1].tobytes())
            self.assertEqual(edits[2].tobytes(),edits[3].tobytes())
            self.assertNotEqual(edits[0].tobytes(),edits[2].tobytes())

    def test_permutations(self):
        for word in ("signal","honey","ice cream","a b a","z","q","ABC"):
            blank=Image.new("RGB",(512,512),"#cee1df")
            rect,edits,info=make(blank,word,(10,5,345,69))
            imgs=render(blank,rect,edits)
            self.assertEqual(info["palindrome"],int(word==word[::-1]))
            self.assertEqual(info["letters"],len(word))
            wanted=imgs[0].histogram()
            for img,piece in zip(imgs,edits):
                self.assertEqual(img.histogram(),wanted)
                self.assertEqual(img.crop(rect).tobytes(),piece.tobytes())
                img.paste(blank.crop(rect),rect)
                self.assertEqual(img.tobytes(),blank.tobytes())
            flip=Image.Transpose.FLIP_LEFT_RIGHT
            self.assertEqual(edits[0].tobytes(),edits[3].transpose(flip).tobytes())
            self.assertEqual(edits[1].tobytes(),edits[2].transpose(flip).tobytes())


if __name__=="__main__":
    unittest.main()
