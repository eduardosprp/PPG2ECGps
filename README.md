# PPG2ECGps

Authors: Eduardo Lopes Dias and Alon Banai

This repository contains an implementation of the PPG2ECGps model proposed by
Tang, Qunfeng, et al. [1], along with enhanced results from applying the model
to the BIDMC [2] and MIMIC IV [3] waveform datasets. Our implementation
includes improvements in data augmentation and signal filtering for better
performance.

The repository consists of jupyter notebooks for data analysis and
visualization and python source files containing all function definitions.

The preprocessing, training, and analysis pipeline was implemented separately
for the data augmentation and signal filtering tasks. However, both pipelines
share the same deep learning architecture definition
(`Filtering/model_alon.py`) and training parameters.

This work was developed as part of the Deep Learning for Physiological Signals
course at the Technion.

[1] Tang, Q., Chen, Z., Ward, R., Menon, C., & Elgendi, M. (2023). PPG2ECGps:
An end-to-end subject-specific deep neural network model for electrocardiogram
reconstruction from photoplethysmography signals without pulse arrival time
adjustments. Bioengineering, 10(6), 630.

[2] Pimentel MA, Johnson AE, Charlton PH, Birrenkott D, Watkinson PJ,
Tarassenko L, Clifton DA. Toward a robust estimation of respiratory rate from
pulse oximeters. IEEE Transactions on Biomedical Engineering 2016;64(8):1914–
1923.

[3] Johnson AE, Bulgarelli L, Shen L, Gayles A, Shammout A, Horng S, Pollard
TJ, Hao S, Moody B, Gow B, et al. Mimiciv, a freely accessible electronic
health record dataset. Scientific data 2023;10(1):1. 
