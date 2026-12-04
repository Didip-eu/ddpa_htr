#!/usr/bin/env python3 

import sys
import gzip
from pathlib import Path
import numpy as np
import argparse
import pytest


from PIL import Image
import matplotlib.pyplot as plt

sys.path.insert(0, '/home/nicolas/graz/htr/vre/ddpa_htr')

from libs import transforms as tsf

parser = argparse.ArgumentParser()
parser.add_argument('--padding', choices=['zero','median','noise'], default='zero')
parser.add_argument('line_images', nargs='+')


def mask_line_img( img_file, padding_func ):
    img_path = Path( img_file )
    with Image.open(img_path) as img, gzip.GzipFile( img_path.with_suffix('.bool.npy.gz')) as msk_in:
        binary_mask_hw = np.load( msk_in )
        img_array_hwc = padding_func( np.array( img ), binary_mask_hw, channel_dim=2 )
        plt.imshow( img_array_hwc )#.transpose(2,0,1) )
        plt.show()
        

if __name__ == '__main__':

    args = parser.parse_args()

    padding_func = tsf.bbox_zero_pad
    if args.padding == 'noise':
        padding_func = tsf.bbox_noise_pad
    elif args.padding == 'median':
        padding_func = tsf.bbox_median_pad
    for img_file in args.line_images:
        mask_line_img( img_file, padding_func )


def test_zero_pad():
    mask_line_img('/tmp/line_dump/302a80abc5db170148c8c35e223a986c-l9.png', tsf.bbox_zero_pad)

def test_median_pad():
    mask_line_img('/tmp/line_dump/302a80abc5db170148c8c35e223a986c-l9.png', tsf.bbox_median_pad)

def test_noise_pad():
    mask_line_img('/tmp/line_dump/302a80abc5db170148c8c35e223a986c-l9.png', tsf.bbox_noise_pad)
