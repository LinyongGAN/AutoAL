This repository is forked from haizailache999/AutoAL. The modification are as follows to adapt to my experiment settings:

1. Four datasets were utilized:

|dataset|init|acq per round|
|--|--|--|
|CIFAR-10|5000|2000|
|SVHN|500|200|
|CIFAR-100|5000|2000|
|CINIC-10|5000|2000|

Several data augmentation were applied. 

2. Active learning settings: 5 rounds

3. Early stopping condition: training set accuracy reaches 0.99

4. Student model training protocol: learning rate; optimizer; batch size; 10% validation set devided from training set

5. 10 experiments repeated, with seeds from 42 to 51

6. This repository contains baselines as follows: BADGE, AutoAL, Deep BALD, VAAL


## Data Preparation
Download image classification datasets (e.g., Cifar-10, Cifar-100, SVHN, or Caltech101) and put them under some address. Then it can be associated into the code script by modifying `DATA_ROOT` variable in file `./data.py`

CIFAR-10, CIFAR-100, SVHN are automatically downloaded before training. CINIC-10 should be downloaded manually by the script below:

```bash
mkdir CINIC10
cd CINIC10
wget https://datashare.is.ed.ac.uk/bitstream/handle/10283/3192/CINIC-10.tar.gz
tar -xzf CINIC-10.tar.gz
```

## Quick Start
 Run TOD active learning experiment on different datasets:
 ```
 bash ./scripts/train_cifar10_vaal.sh
 ```

### Training
Before start training, please following the checklists to config your training:

1. Go to parameters.py, choose the dataset, and config some network parameters.
2. Go to arguments.py, config the training parameters. Some important parameters:
   ```yaml
   ALstrategy: RandomSampling (Must be a strategy included in query_strategies/__init__.py. No matter which to choose won't effect the code running but just the final output file name, can simply use RandomSampling as a test.)
   quota: Final AL strategy acquired numbers.
   batch: In each AL round, how many new images to acquire. The nubmer of AL rounds will be quota/batch.
   initseed: The original random sampled size. The size of final labeled data will be initseed+quota
   dataset_name: Which dataset to use. The name is from parameters.py.
   ratio: Equals to batch/total training size of the dataset. (i.e. CIFAR10 and CIFAR100 is 50000 for the total training size.)
3. Go to demo_final.py, in line 150, change the range of q_number to the total training size of the dataset.
   
Then you are good to run:
```bash
python3 demo_final.py
```
The final result will be recorded in result/ folder.

## 📚 Citation
```bibtex
@article{wang2024autoal,
  title={AutoAL: Automated Active Learning with Differentiable Query Strategy Search},
  author={Wang, Yifeng and Zhan, Xueying and Huang, Siyu},
  journal={arXiv preprint arXiv:2410.13853},
  year={2024}
}
```
