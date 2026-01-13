# A Hybrid Feature Interaction Framework for Bi-Temporal Change Detection in Complex Environments

## Requirements
```ruby
cuda: 11.0  
python: 3.6.9  
pytorch: 1.7.0  
torchvision: 0.8.1 
```

## Quick start
Run a demo to get started as follows:  
```ruby
python demo.py
```
After that, you can find the prediction results in `HFIF/samples/`

<div align = center>
<img src="image/demo_example.jpg" alt="Cover" width="50%"/> 
</div>



## Train
You can find `HFIF/cfgs/config.py` to set the training parameter.
```ruby
python train.py
```
## Test  
After training, you can put weight in `HFIF/Datasets`.  
Then, run a cal_acc.py to get started as follows: 
```ruby
python cal_acc.py
```
You can set `show_result = True` in `cal_acc.py` to show the result for each pairs.

<div align = center>
<img src="image/cal_acc_image.png" alt="Cover" width="80%"/> 
</div>

## Data structure
### Train Data Path
```ruby
train_dataset  
  |- train_dataset 
      |- image1, image2, gt  
  |- val_dataset  
      |- image1, image2, gt  
  |- train.txt
  |- val.txt
```

### Test Data Path
```ruby
test_dataset  
  |- A 
      |- image1 
  |- B  
      |- image2 
  |- label
      |- gt 
```

### Data Download
LEVIR-CD: https://justchenhao.github.io/LEVIR/  

WHU-CD: https://study.rsgis.whu.edu.cn/pages/download/building_dataset.html  

