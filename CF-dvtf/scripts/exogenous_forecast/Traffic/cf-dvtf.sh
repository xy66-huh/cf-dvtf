export CUDA_VISIBLE_DEVICES=0

model_name=cf-dvtf
des='cf-dvtf-MS'

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_96 \
  --model $model_name \
  --data custom \
  --features MS \
  --correlation_kernel_size 17 \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --dec_in 862 \
  --patch_len 96 \
  --d_model 1024 \
  --d_ff 1024 \
  --lam 1 \
  --gam 1 \
  --des $des \
  --batch_size 16 \
  --learning_rate 0.0001 \
  --itr 1

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_192 \
  --model $model_name \
  --data custom \
  --features MS \
  --correlation_kernel_size 1 \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --dec_in 862 \
  --patch_len 16 \
  --d_model 1024 \
  --d_ff 1024 \
  --lam 1 \
  --gam 0.5 \
  --des $des \
  --batch_size 16 \
  --learning_rate 0.0001 \
  --itr 1

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_336 \
  --model $model_name \
  --data custom \
  --features MS \
  --correlation_kernel_size 1 \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --dec_in 862 \
  --patch_len 16 \
  --d_model 1024 \
  --d_ff 1024 \
  --lam 1 \
  --gam 0.5 \
  --des $des \
  --batch_size 16 \
  --learning_rate 0.0001 \
  --itr 1

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_720 \
  --model $model_name \
  --data custom \
  --features MS \
  --correlation_kernel_size 1 \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --dec_in 862 \
  --patch_len 16 \
  --d_model 1024 \
  --d_ff 2048 \
  --lam 1 \
  --gam 0.5 \
  --des $des \
  --batch_size 16 \
  --learning_rate 0.0001 \
  --itr 1