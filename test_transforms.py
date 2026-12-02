import tempfile
import unittest
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from vision import Images,MEAN,STD
from study import CLASSES


class TransformsTest(unittest.TestCase):
    def test_numeric_contract(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'sample.png'
            Image.new('RGB',(16,20),(25,128,255)).save(path)
            row=dict(path=path.name,box='1 2 15 18',id='one',label=CLASSES[0])
            modes=('standard',) if len(CLASSES)==2 else ('full-minimal','full-processed','crop-minimal','crop-processed')
            for mode in modes:
                ds=Images([row],path.parent,mode,False)
                x,_,_=ds[0]
                self.assertEqual(tuple(x.shape),(3,224,224))
                self.assertTrue(torch.equal(x,ds[0][0]))
                value=x[:,0,0].numpy()
                if mode=='standard' or mode.endswith('-processed'):
                    value=value*np.array(STD)+MEAN
                with Image.open(path) as im:
                    target=np.array(im.convert('L').convert('RGB') if mode=='standard' else im)[5,5]/255
                np.testing.assert_allclose(value,target,atol=1e-6)
            if len(CLASSES)==5:
                with self.assertRaises(ValueError):
                    Images([dict(row,box='')],path.parent,'crop-processed',False)[0]
