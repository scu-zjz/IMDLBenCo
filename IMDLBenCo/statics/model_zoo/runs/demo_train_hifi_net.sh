base_dir="./output_dir_hifi_net"
mkdir -p ${base_dir}
# ImageNet HRNet-W18-small-v2 weights: models/hrnet_w18_small_v2.pth in
# https://github.com/CHELSEA234/HiFi_IFDL

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 \
torchrun  \
    --standalone    \
    --nnodes=1     \
    --nproc_per_node=7 \
./train.py \
    --model HiFi_Net \
    --hrnet_pretrain_path "./checkpoints/hifi_net/hrnet_w18_small_v2.pth" \
    --world_size 1 \
    --batch_size 1 \
    --accum_iter 4 \
    --data_path "./data/CASIA2.0" \
    --epochs 200 \
    --lr 1e-4 \
    --min_lr 1e-6 \
    --weight_decay 0.05 \
    --warmup_epochs 2 \
    --image_size 512 \
    --if_resizing \
    --if_not_amp \
    --test_data_path "./data/CASIA1.0" \
    --test_batch_size 2 \
    --test_period 4 \
    --log_per_epoch_count 20 \
    --output_dir ${base_dir}/ \
    --log_dir ${base_dir}/ \
    --seed 42 \
    --num_workers 8 \
2> ${base_dir}/error.log 1>${base_dir}/logs.log
