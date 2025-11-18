# MODEL_PATH=/home/gongchuanyang/GNN-RAG-office/llm/Llama-2-7b-chat-hf
# MODEL_PATH=/home/gongchuanyang/GNN-RAG-office/llm/rmanluo/RoG
MODEL_PATH=/home/gongchuanyang/GNN-RAG/llm/rmanluo/RoG

# DATASET_LIST="datasets/joint_training/align/cwq/cwq_train.jsonl datasets/joint_training/align/webqsp/webqsp_train.jsonl datasets/joint_training/qa/webqsp/webqsp_train.jsonl datasets/joint_training/qa/cwq/cwq_train.jsonl datasets/joint_training/ExplainQAData/cwq/cwq_train_1000.jsonl datasets/joint_training/ExplainQAData/webqsp/webqsp_train_1000.jsonl"
DATASET_LIST="/home/gongchuanyang/GNN-RAG-office/llm/src/datasets/joint_training/align/webqsp/webqsp_train.jsonl
/home/gongchuanyang/GNN-RAG-office/llm/src/datasets/joint_training/align/cwq/cwq_train.jsonl
/home/gongchuanyang/GNN-RAG-office/llm/src/datasets/joint_training/qa/webqsp/webqsp_train.jsonl
/home/gongchuanyang/GNN-RAG-office/llm/src/datasets/joint_training/qa/cwq/cwq_train.jsonl
"
# DATASET_LIST="/home/gongchuanyang/GNN-RAG-office/llm/src/datasets/joint_training/align/cwq/cwq_train.jsonl /home/gongchuanyang/GNN-RAG-office/llm/src/datasets/joint_training/qa/cwq/cwq_train.jsonl"
SAVE_NAME=RoG
SAVE_PATH=save_models_mixed_data_w_all/${SAVE_NAME}
ADD_REL=False


# accelerate launch  --mixed_precision=bf16 --main_process_port=8895 --config_file config/deepspeed_zero3.yml 
# accelerate launch --config_file /home/gongchuanyang/GNN-RAG-office/llm/config/deepspeed_zero3.yml 
python src/joint_training/joint_finetuning.py\
    --model_name_or_path ${MODEL_PATH} \
    --data_path_list ${DATASET_LIST}  \
    --output_dir ${SAVE_PATH} \
    --add_rel_token ${ADD_REL} \
    --bf16 True \
    --num_train_epochs 4 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --gradient_accumulation_steps 2 \
    --evaluation_strategy "no" \
    --save_strategy "no" \
    --save_steps 500 \
    --save_total_limit 1 \
    --learning_rate 5e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --gradient_checkpointing True \
    --run_name ${SAVE_NAME}\
    --use_peft \
    --save_merged \
    --overwrite_output_dir
   

