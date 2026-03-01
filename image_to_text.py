import easyocr
import csv
import os
import numpy as np
import pandas as pd
import cv2
import re


def predict_number_plate(img, ocr):
    result = ocr.ocr(img, cls=True)
    texts = []
    for line in result:
        if line[1][1] >= 0.75:  # Filter high confidence texts
            texts.append(line[1][0])
    
    # Handle multi-line plates by sorting based on vertical position
    sorted_texts = sorted(texts, key=lambda x: x[0][0][1])
    combined_text = ''.join([re.sub(r'[^a-zA-Z0-9]', '', text) for text in sorted_texts])
    
    return combined_text if combined_text else None, None
