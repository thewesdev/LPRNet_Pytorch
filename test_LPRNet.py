# -*- coding: utf-8 -*-
# /usr/bin/env/python3

'''
test pretrained model.
Author: aiboy.wei@outlook.com .
'''

from data.load_data import CHARS, DEFAULT_DATASET_ROOT, LPRDataLoader, RodoSolALPRDataset, _transform_image
from PIL import Image, ImageDraw, ImageFont
from model.LPRNet import build_lprnet
from utils import compute_accuracy, str2bool, to_label_array
# import torch.backends.cudnn as cudnn
from torch.autograd import Variable
import torch.nn.functional as F
from torch.utils.data import *
from torch import optim
import torch.nn as nn
import numpy as np
import argparse
import torch
import time
import cv2
import os

def get_parser():
    parser = argparse.ArgumentParser(description='parameters to train net')
    parser.add_argument('--img_size', default=[94, 24], nargs=2, type=int,
                        metavar=('WIDTH', 'HEIGHT'), help='rectified plate size')
    parser.add_argument('--dataset_root', default=DEFAULT_DATASET_ROOT,
                        help='RodoSol root containing split.txt and images/')
    parser.add_argument('--test_split', default='testing', choices=['testing', 'validation'],
                        help='official RodoSol split to evaluate')
    parser.add_argument('--test_img_dirs', default='',
                        help='optional comma-separated directories of cropped, labeled plate images')
    parser.add_argument('--dropout_rate', default=0, type=float, help='dropout rate.')
    parser.add_argument('--lpr_max_len', default=7, type=int, help='license plate number max length.')
    parser.add_argument('--test_batch_size', default=128, type=int, help='testing batch size.')
    parser.add_argument('--phase_train', default=False, type=str2bool, help='train or test phase flag.')
    parser.add_argument('--num_workers', default=4, type=int, help='Number of workers used in dataloading')
    parser.add_argument('--cuda', default=True, type=str2bool, help='Use cuda to train model')
    parser.add_argument('--show', default=False, type=str2bool, help='show test image and its predict result or not.')
    parser.add_argument('--pretrained_model', default='./weights/brazil/Final_LPRNet_model.pth',
                        help='Brazilian plate checkpoint produced by train_LPRNet.py')
    parser.add_argument('--image', default='',
                        help='optional single image to recognize')
    parser.add_argument('--input_mode', default='annotation',
                        choices=['annotation', 'cropped', 'resized'],
                        help=('single-image input: rectify with annotation corners, '
                              'resize an already-cropped plate, or use a plate already '
                              'at img_size'))
    parser.add_argument('--annotation', default='',
                        help='annotation .txt for input_mode=annotation; defaults to image sidecar')
    parser.add_argument('--output_crop', default='',
                        help='where to save the rectified plate crop (single-image mode)')

    args = parser.parse_args()

    return args

def collate_fn(batch):
    imgs = []
    labels = []
    lengths = []
    for _, sample in enumerate(batch):
        img, label, length = sample
        imgs.append(torch.from_numpy(img))
        labels.extend(label)
        lengths.append(length)
    labels = to_label_array(labels)

    return (torch.stack(imgs, 0), torch.from_numpy(labels), lengths)

def test():
    args = get_parser()
    args.cuda = args.cuda and torch.cuda.is_available()

    lprnet = build_lprnet(lpr_max_len=args.lpr_max_len, phase=args.phase_train, class_num=len(CHARS), dropout_rate=args.dropout_rate)
    device = torch.device("cuda:0" if args.cuda else "cpu")
    lprnet.to(device)
    print("Successful to build network!")

    # load pretrained model
    if args.pretrained_model:
        lprnet.load_state_dict(torch.load(args.pretrained_model, map_location=device))
        print("load pretrained model successful!")
    else:
        print("[Error] Can't found pretrained mode, please check!")
        return False

    if args.image:
        try:
            recognize_image(lprnet, device, args)
        finally:
            cv2.destroyAllWindows()
        return
    if args.input_mode != 'annotation' or args.annotation or args.output_crop:
        raise ValueError('--input_mode, --annotation, and --output_crop require --image.')

    if args.test_img_dirs:
        test_img_dirs = os.path.expanduser(args.test_img_dirs)
        test_dataset = LPRDataLoader(test_img_dirs.split(','), args.img_size, args.lpr_max_len)
    else:
        test_dataset = RodoSolALPRDataset(
            args.dataset_root, args.test_split, args.img_size, args.lpr_max_len)
    try:
        Greedy_Decode_Eval(lprnet, test_dataset, args)
    finally:
        cv2.destroyAllWindows()


def greedy_decode(logits):
    blank = len(CHARS) - 1
    decoded = []
    previous = None
    for class_id in np.argmax(logits, axis=0):
        class_id = int(class_id)
        if class_id != blank and class_id != previous:
            decoded.append(class_id)
        previous = class_id
    return ''.join(CHARS[class_id] for class_id in decoded if class_id != blank)


def recognize_image(net, device, args):
    image_path = os.path.abspath(os.path.expanduser(args.image))
    if not os.path.isfile(image_path):
        raise FileNotFoundError('Image not found: {}'.format(image_path))
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError('Could not read image: {}'.format(image_path))

    width, height = args.img_size
    annotation_path = ''
    label = ''
    corners = None
    if args.input_mode == 'annotation':
        annotation_path = args.annotation or os.path.splitext(image_path)[0] + '.txt'
        annotation_path = os.path.abspath(os.path.expanduser(annotation_path))
        if not os.path.isfile(annotation_path):
            raise FileNotFoundError('Annotation not found: {}'.format(annotation_path))
        label, corners = RodoSolALPRDataset._read_annotation(annotation_path)
        source = np.asarray(corners, dtype=np.float32)
        target = np.asarray([
            [0, 0], [width - 1, 0],
            [width - 1, height - 1], [0, height - 1],
        ], dtype=np.float32)
        transform = cv2.getPerspectiveTransform(source, target)
        crop = cv2.warpPerspective(
            image, transform, (width, height), flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE)
    elif args.input_mode == 'cropped':
        crop = cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)
    else:
        actual_height, actual_width = image.shape[:2]
        if (actual_width, actual_height) != (width, height):
            raise ValueError(
                'The resized plate must be {}x{} pixels, but the image is {}x{}.'
                .format(width, height, actual_width, actual_height))
        crop = image

    crop_path = args.output_crop or os.path.splitext(image_path)[0] + '_plate_crop.png'
    crop_path = os.path.abspath(os.path.expanduser(crop_path))
    if not cv2.imwrite(crop_path, crop):
        raise OSError('Could not save rectified plate crop: {}'.format(crop_path))

    tensor = torch.from_numpy(_transform_image(crop)).unsqueeze(0).to(device)
    net.eval()
    with torch.no_grad():
        logits = net(tensor)[0].detach().cpu().numpy()
    prediction = greedy_decode(logits)

    print('Image: {}'.format(image_path))
    print('Input mode: {}'.format(args.input_mode))
    if annotation_path:
        print('Annotation: {}'.format(annotation_path))
        print('Ground truth: {}'.format(label))
        print('Crop corners (top-left, top-right, bottom-right, bottom-left): {}'.format(corners))
    print('Model input image ({}x{}) saved to: {}'.format(width, height, crop_path))
    print('Prediction: {}'.format(prediction))

def Greedy_Decode_Eval(Net, datasets, args):
    # Use eval mode so BatchNorm and Dropout behave correctly for inference.
    Net.eval()
    if len(datasets) == 0:
        print("[Error] No images found in the test set, please check your data path.")
        return

    # Do not shuffle during evaluation. The network normalises features by a
    # batch-wide mean, so fixed batches are required for the accuracy to be
    # reproducible across runs (issue #39).
    data_loader = DataLoader(datasets, args.test_batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    Tp = 0
    Tn_1 = 0
    Tn_2 = 0
    t1 = time.time()
    for images, labels, lengths in data_loader:
        start = 0
        targets = []
        for length in lengths:
            label = labels[start:start+length]
            targets.append(label)
            start += length
        targets = np.array([el.numpy() for el in targets])
        imgs = images.numpy().copy()

        if args.cuda:
            images = Variable(images.cuda())
        else:
            images = Variable(images)

        # forward
        prebs = Net(images)
        # greedy decode
        prebs = prebs.cpu().detach().numpy()
        preb_labels = list()
        for i in range(prebs.shape[0]):
            preb = prebs[i, :, :]
            preb_label = list()
            for j in range(preb.shape[1]):
                preb_label.append(np.argmax(preb[:, j], axis=0))
            no_repeat_blank_label = list()
            pre_c = preb_label[0]
            if pre_c != len(CHARS) - 1:
                no_repeat_blank_label.append(pre_c)
            for c in preb_label: # dropout repeate label and blank label
                if (pre_c == c) or (c == len(CHARS) - 1):
                    if c == len(CHARS) - 1:
                        pre_c = c
                    continue
                no_repeat_blank_label.append(c)
                pre_c = c
            preb_labels.append(no_repeat_blank_label)
        for i, label in enumerate(preb_labels):
            # show image and its predict label
            if args.show:
                show(imgs[i], label, targets[i])
            if len(label) != len(targets[i]):
                Tn_1 += 1
                continue
            if (np.asarray(targets[i]) == np.asarray(label)).all():
                Tp += 1
            else:
                Tn_2 += 1
    Acc = compute_accuracy(Tp, Tn_1, Tn_2)
    print("[Info] Test Accuracy: {} [{}:{}:{}:{}]".format(Acc, Tp, Tn_1, Tn_2, (Tp+Tn_1+Tn_2)))
    t2 = time.time()
    print("[Info] Test Speed: {}s 1/{}]".format((t2 - t1) / len(datasets), len(datasets)))

def show(img, label, target):
    img = np.transpose(img, (1, 2, 0))
    img *= 128.
    img += 127.5
    img = img.astype(np.uint8)

    lb = ""
    for i in label:
        lb += CHARS[i]
    tg = ""
    for j in target.tolist():
        tg += CHARS[int(j)]

    flag = "F"
    if lb == tg:
        flag = "T"
    # img = cv2.putText(img, lb, (0,16), cv2.FONT_HERSHEY_COMPLEX_SMALL, 0.6, (0, 0, 255), 1)
    img = cv2ImgAddText(img, lb, (0, 0))
    cv2.imshow("test", img)
    print("target: ", tg, " ### {} ### ".format(flag), "predict: ", lb)
    cv2.waitKey()
    cv2.destroyAllWindows()

def cv2ImgAddText(img, text, pos, textColor=(255, 0, 0), textSize=12):
    if (isinstance(img, np.ndarray)):  # detect opencv format or not
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    fontText = ImageFont.truetype("data/NotoSansCJK-Regular.ttc", textSize, encoding="utf-8")
    draw.text(pos, text, textColor, font=fontText)

    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


if __name__ == "__main__":
    test()
