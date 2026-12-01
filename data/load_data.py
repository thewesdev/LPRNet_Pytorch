from torch.utils.data import Dataset
import numpy as np
import cv2
import os
import re

from utils import encode_label, imread_unicode

# Brazilian legacy and Mercosur plates contain seven uppercase alphanumeric
# characters. The final class is reserved for CTC's blank token.
CHARS = list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-')
DEFAULT_DATASET_ROOT = os.environ.get('RODOSOL_DATASET_ROOT') or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'datasets', 'RodoSol-ALPR')

CHARS_DICT = {char:i for i, char in enumerate(CHARS)}


def _transform_image(image):
    image = image.astype('float32')
    image -= 127.5
    image *= 0.0078125
    return np.transpose(image, (2, 0, 1))


class LPRDataLoader(Dataset):
    def __init__(self, img_dir, imgSize, lpr_max_len, PreprocFun=None):
        self.img_dir = img_dir
        self.img_paths = []
        for i in range(len(img_dir)):
            for root, _, filenames in os.walk(img_dir[i]):
                self.img_paths.extend(
                    os.path.join(root, filename)
                    for filename in filenames
                    if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
                )
        # Deterministic order so evaluation is reproducible; the training
        # DataLoader shuffles each epoch on its own.
        self.img_paths.sort()
        self.img_size = imgSize
        self.lpr_max_len = lpr_max_len
        if PreprocFun is not None:
            self.PreprocFun = PreprocFun
        else:
            self.PreprocFun = self.transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        filename = self.img_paths[index]
        Image = imread_unicode(filename)
        height, width, _ = Image.shape
        if height != self.img_size[1] or width != self.img_size[0]:
            Image = cv2.resize(Image, self.img_size)
        Image = self.PreprocFun(Image)

        basename = os.path.basename(filename)
        imgname, suffix = os.path.splitext(basename)
        imgname = imgname.split("-")[0].split("_")[0]
        label = encode_label(imgname, CHARS_DICT)

        if len(label) > self.lpr_max_len:
            raise ValueError(
                "Plate {!r} has {} characters, exceeding lpr_max_len={}.".format(
                    imgname, len(label), self.lpr_max_len))

        return Image, label, len(label)

    def transform(self, img):
        return _transform_image(img)


class RodoSolALPRDataset(Dataset):
    """RodoSol full-frame images cropped using their four plate corners.

    The official split file is used as-is. By default only cars with Brazilian
    legacy (``cars-br``) and Mercosur (``cars-me``) plates are included.
    """

    def __init__(self, root, split, img_size=(94, 24), lpr_max_len=7,
                 categories=('cars-br', 'cars-me'), PreprocFun=None):
        self.root = os.path.abspath(os.path.expanduser(root))
        self.img_size = tuple(img_size)
        self.lpr_max_len = lpr_max_len
        self.PreprocFun = PreprocFun or _transform_image
        self.categories = set(categories)
        split_file = os.path.join(self.root, 'split.txt')
        if not os.path.isfile(split_file):
            raise FileNotFoundError(
                "RodoSol split file not found: {}. Set --dataset_root to the "
                "directory containing split.txt and images/.".format(split_file))

        self.samples = []
        with open(split_file, 'r', encoding='utf-8-sig') as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    relative_path, sample_split = line.split(';', 1)
                except ValueError:
                    raise ValueError(
                        "Malformed row {} in {}: expected image_path;split.".format(
                            line_number, split_file))
                relative_path = relative_path.strip().replace('\\', '/').lstrip('./')
                parts = relative_path.split('/')
                if len(parts) < 2 or parts[1] not in self.categories:
                    continue
                if sample_split.strip().lower() != split.lower():
                    continue

                image_path = os.path.join(self.root, *parts)
                annotation_path = os.path.splitext(image_path)[0] + '.txt'
                if not os.path.isfile(image_path):
                    raise FileNotFoundError("RodoSol image not found: {}".format(image_path))
                if not os.path.isfile(annotation_path):
                    raise FileNotFoundError("RodoSol annotation not found: {}".format(annotation_path))

                label, corners = self._read_annotation(annotation_path)
                plate_pattern = (r'[A-Z]{3}[0-9]{4}' if parts[1] == 'cars-br'
                                 else r'[A-Z]{3}[0-9][A-Z][0-9]{2}')
                if re.fullmatch(plate_pattern, label) is None:
                    layout = 'legacy' if parts[1] == 'cars-br' else 'Mercosur'
                    raise ValueError(
                        "Plate {!r} in {} does not match the Brazilian {} format.".format(
                            label, annotation_path, layout))
                if len(label) > self.lpr_max_len:
                    raise ValueError(
                        "Plate {!r} in {} has {} characters, exceeding "
                        "lpr_max_len={}.".format(label, annotation_path, len(label), self.lpr_max_len))
                # Fail during dataset construction so a bad annotation is
                # reported before a long training run starts.
                encode_label(label, CHARS_DICT)
                self.samples.append((image_path, label, corners))

        if not self.samples:
            raise ValueError(
                "No RodoSol car images found for split {!r} in {}. Expected "
                "the official values: training, validation, or testing.".format(split, split_file))

    @staticmethod
    def _read_annotation(annotation_path):
        fields = {}
        with open(annotation_path, 'r', encoding='utf-8-sig') as file:
            for line in file:
                if ':' not in line:
                    continue
                key, value = line.split(':', 1)
                fields[key.strip().lower()] = value.strip()

        label = fields.get('plate', '').upper()
        if not label or re.fullmatch(r'[A-Z0-9]+', label) is None:
            raise ValueError(
                "Invalid Brazilian plate label {!r} in {}. Expected uppercase "
                "letters and digits.".format(label, annotation_path))
        corner_values = fields.get('corners', '').split()
        if len(corner_values) != 4:
            raise ValueError(
                "Expected four plate corners in {}.".format(annotation_path))
        try:
            corners = [tuple(float(value) for value in point.split(','))
                       for point in corner_values]
        except ValueError:
            raise ValueError("Invalid plate corner coordinates in {}.".format(annotation_path))
        if any(len(point) != 2 for point in corners):
            raise ValueError("Invalid plate corner coordinates in {}.".format(annotation_path))
        return label, corners

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, plate, corners = self.samples[index]
        image = imread_unicode(image_path)

        width, height = self.img_size
        source = np.asarray(corners, dtype=np.float32)
        target = np.asarray([
            [0, 0], [width - 1, 0],
            [width - 1, height - 1], [0, height - 1],
        ], dtype=np.float32)
        transform = cv2.getPerspectiveTransform(source, target)
        plate_image = cv2.warpPerspective(
            image, transform, (width, height), flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE)
        plate_image = self.PreprocFun(plate_image)
        label = encode_label(plate, CHARS_DICT)
        return plate_image, label, len(label)
