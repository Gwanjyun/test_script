export MODEL_NAME="/root/FLUX.2-dev"
export INSTANCE_DIR="/root/pokemon/pokemon_dataset"
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
export num_processes="8"
export train_batch_size=1
export iter_step=100
export OUTPUT_DIR="trained-flux2_gpu=${num_processes}_bs=${train_batch_size}_iter=${iter_step}"

total_step=$iter_step
start=$(date +%s%3N)
exec > >(tee -a "${OUTPUT_DIR}.log") 2>&1

CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES \
   accelerate launch --config_file ./accelerate_config.yaml \
  --num_processes=$num_processes \
  ./train_dreambooth_lora_flux2.py \
  --pretrained_model_name_or_path=$MODEL_NAME  \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --mixed_precision="bf16" \
  --instance_prompt="a photo of pokemon" \
  --resolution=1024 \
  --rank=16 \
  --lora_alpha=16 \
  --train_batch_size=$train_batch_size \
  --dataloader_num_workers=8 \
  --guidance_scale=1 \
  --gradient_accumulation_steps=1 \
  --optimizer="adamw" \
  --learning_rate=1e-5 \
  --report_to="tensorboard" \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=$iter_step \
  --seed="0" \
  --gradient_checkpointing

end=$(date +%s%3N)
cost=$((end - start))
avg=$(echo "scale=2; $cost / $total_step" | bc)
echo "总耗时: ${cost} ms"
echo "平均耗时: ${avg} ms"