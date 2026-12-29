base_dir="./eval_robust_dir_mesorch"
mkdir -p ${base_dir}

CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun  \
    --standalone    \
    --nnodes=1     \
    --nproc_per_node=4 \
./test_robust.py \
    --model Mesorch \
    --world_size 1 \
    --test_data_path "<your own path>/CASIA1.0" \
    --checkpoint_path "<your own path>/mesorch-98.pth" \
    --test_batch_size 2 \
    --image_size 512 \
    --if_resizing \
    --output_dir ${base_dir}/ \
    --log_dir ${base_dir}/ \
    --seed 42 \
2> ${base_dir}/error.log 1>${base_dir}/logs.log