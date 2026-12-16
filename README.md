# usth-ml-project

## Tools to install
- python - 3.12.3
- docker

## Setup
- python3 -m venv projectvenv
- source projectvenv/bin/activate
- sudo projectvenv/bin/pip install -r requirements.txt
- dvc remote add --local -d storage <pathToData>

## Problems on the original scripts
DL:
- The title of the categorical datas was not parsed correctly, it didn't compile
- Creation of a validation set
- The tokenizer was fit on the hole dataset