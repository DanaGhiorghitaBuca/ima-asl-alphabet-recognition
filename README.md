# ima_asl_alphabet_recognition
Classify images of hand gestures for the American Sign Language (ASL) alphabet.


## Setup (VS Code)

1. brew install python@3.12 
2. python3.12 -m venv .venv && source .venv/bin/activate 
3. pip install --upgrade pip 
4. Open the `ima_asl_alphabet_recognition` folder, select the interpreter that has PyTorch (Cmd+Shift+P > Python: Select Interpreter).
5. Set python3.12 -m venv .venv && source .venv/bin/activate
6. `pip install -r requirements.txt`


## Run
```
python3 src/train_model.py --epochs 1 --warmup 1 --limit 2000 --workers 0   # smoke test
python3 src/train_model.py                                                  # full run


python3 src/evaluate.py                                     # (the same args --seed/--val-frac/--limit as train_model.py)


python3 src/grafic.py
python3 src/grafic.py --image sources/asl_alphabet_test/asl_alphabet_test/A_test.jpg --limit 30000


python3 src/predict.py sources/asl_alphabet_test            # every image in a folder
python src/predict.py path/to/photo.jpg                     # predict for one image


python3 src/output.py --format onnx


python3 src/quantization.py         (same --limit/--seed/--val-frac as training_model.py)



Dataset: 29 classes (A-Z, del, nothing, space), 3000 images each. 
The Kaggle test set is only 28 images.