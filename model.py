import yaml
from ultralytics import YOLO

# Fix relative paths 
p = 'dataset/data.yaml'
d = yaml.safe_load(open(p))
d['path'] = 'dataset'
d['train'], d['val'], d['test'] = 'train/images', 'valid/images', 'test/images'
yaml.safe_dump(d, open(p, 'w'), sort_keys=False)
print("Classes:", d['names'])

# training 
model = YOLO('yolo11n.pt')
results = model.train(
    data="dataset/data.yaml",
    epochs=100,
    imgsz=416,       
    batch=16,
    patience=25      # stops early if accuracy plateaus
)

# convert to ncnn format for Raspberry Pi
best = f"{results.save_dir}/weights/best.pt"
YOLO(best).export(format="ncnn", imgsz=416)
