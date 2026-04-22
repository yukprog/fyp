# Ancient Script Decipherment (FYP)
Student: YUK Wai Hei (57845230)
Supervisor: Prof WONG, Ka Chun

## Descriptions
This repository contains the source code for the Final Year Project "Ancient Script Decipherment: Comparative Analysis of Sumerian Cuneiform and Early Chinese Characters".

### Setup and Reproduction
To run this project, please follow these steps:

#### 1. Download Required Assets:
The datasets, trained models, and data splits are too large for GitHub and are hosted separately. Please download them from the following link:
https://drive.google.com/file/d/1xk51m3SJTvi4hnBNzHalqM3GZoh0BJzP/view?usp=drive_link

#### 2. Set Up the Project Directory:
After downloading and unzipping the file, place the contents (datasets, models, reproducibility) into the root of this project folder. The final directory structure should look like this:
```
fyp/
├── .git/
├── code/
├── datasets/      <-- From downloaded zip
├── models/        <-- From downloaded zip
├── reproducibility/ <-- From downloaded zip
├── .gitignore
├── README.md
└── ... (other source files)
```
#### 3. Set Up the Python Environment:
It is recommended to use a virtual environment.
```
pip install -r requirements.txt
```
#### 4. Run the Evaluation:
You can reproduce the benchmark results using the run_benchmark_evaluation.py script. For example:
```
# To reproduce the visual branch
python -m code.siamese_network.train_eval.run_benchmark_evaluation --visual_json_path "reproducibility/data_split.json" --structural_json_path "reproducibility/graph_split.json" --dataset_names jgw_hust_obc_deciphered cuneiform_cdli --fusion_mode "symmetric-cross-attention" --k_neighbors 5 --batch_size 128 --model_type "hybrid_ssn" --model_path "models/hybrid_ssn/hybrid_ssn_model.pth"

# To reproduce the structural branch
python -m code.siamese_network.train_eval.run_benchmark_evaluation --visual_json_path "reproducibility/data_split.json" --structural_json_path "reproducibility/graph_split.json" --dataset_names jgw_hust_obc_deciphered cuneiform_cdli --fusion_mode "symmetric-cross-attention" --k_neighbors 5 --batch_size 128 --model_type "gnn" --model_path "models/supcon_gnn_v2_wide_cuneiform_cdli_jgw_hust_obc_deciphered_temp0.1_bs32x6/supcon_gnn_v2_wide_best.pth"

# To reproduce the final fusion model
python -m code.siamese_network.train_eval.run_benchmark_evaluation --model_type "fusion" --model_path "models/fusion_model_symmetric-cross-attention/best_model_final_run_100_epochs.pth" --visual_json_path "reproducibility/data_split.json" --structural_json_path "reproducibility/graph_split.json" --dataset_names jgw_hust_obc_deciphered cuneiform_cdli --fusion_mode "symmetric-cross-attention" --k_neighbors 5 --batch_size 128
```
