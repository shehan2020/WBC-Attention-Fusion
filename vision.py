from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from protocol import CLASSES, path_in

MEAN = (.485,.456,.406)
STD = (.229,.224,.225)


def image_for(path, box, condition):
    with Image.open(path) as src:
        im = src.convert('L').convert('RGB') if len(CLASSES)==2 else src.convert('RGB')
    if condition.startswith('crop-'):
        try:
            l,t,r,b = map(int,box.split())
        except ValueError as exc:
            raise ValueError(f'Pixel box "left top right bottom" required for {path.name}') from exc
        if not (0 <= l < r <= im.width and 0 <= t < b <= im.height):
            raise ValueError(f'Invalid crop in {path.name}')
        im = im.crop((l,t,r,b))
    return im


class Images(Dataset):
    def __init__(self, rows, root, condition, training):
        self.rows, self.root, self.condition = rows, root, condition
        tb = len(CLASSES)==2
        ops = [T.Resize((224,224),interpolation=InterpolationMode.BICUBIC)]
        if training:
            dx = .05 if tb else .1
            ops += [T.RandomHorizontalFlip(.5),
                    T.RandomAffine(7 if tb else 15,translate=(dx,dx),scale=(1-dx,1+dx),
                                   interpolation=InterpolationMode.BILINEAR),
                    T.ColorJitter(.1,.1,0 if tb else .05,0 if tb else .05)]
        ops += [T.ToTensor()]
        if tb or condition.endswith('-processed'):
            ops += [T.Normalize(MEAN,STD)]
        self.transform = T.Compose(ops)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        r = self.rows[i]
        im = image_for(path_in(self.root,r['path']),r['box'],self.condition)
        return self.transform(im), CLASSES.index(r['label']), r['id']
